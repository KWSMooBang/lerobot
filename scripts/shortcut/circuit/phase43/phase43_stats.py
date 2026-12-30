"""T105 statistics (PROTOCOL.md §3) over an episodes table (one row per episode: pair, cond, set, cls ∈ B/A/other/none).

Per (set, condition):
  B, A, none rates — mean over pairs of the per-pair rate (10 episodes each), with a 95% CI from a two-level
  bootstrap (resample pairs, then episodes within each resampled pair; 10,000 draws, percentile);
  norm — mean over pairs of (pair's B rate) / (pair's base_B B rate), pairs with base_B B = 0 left out (counted),
  with the same two-level bootstrap CI (both conditions' episodes resampled; a pair whose resampled base_B B is 0
  is left out of that draw, as in the estimate) — "nearly sufficient" when norm_lo ≥ 0.8 (PROTOCOL §3);
  null — "no effect" when the B-rate CI upper bound < 0.05 and so is the pooled Clopper–Pearson upper bound (the
  bootstrap interval degenerates to [0, 0] when every episode is 0).
Paired comparisons (condition vs reference, per set): mean per-pair difference with the same two-level bootstrap
(pairs resampled jointly for both conditions), Wilcoxon signed-rank p over pairs, Holm-adjusted within a family.

--unit scene (VLABench, PROTOCOL §VLABench): the first level resamples scenes (<task>__<episode>, the two direction
pairs of a scene together) instead of pairs; estimates stay the mean over pairs, and Wilcoxon runs over scene means
of the per-pair differences. Episodes with a non-empty `error` (VLABench physics errors) are dropped, as the evaluator.
Episode resampling within a pair draws Binomial(n, k/n) / n (the same distribution as resampling its n 0/1 outcomes
with replacement), vectorized over draws.

  python phase43_stats.py --episodes <csv> --out <dir> [--families E1,E2] [--draws 10000] [--unit pair|scene]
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


def unit_of(pair: str, unit: str) -> str:
    """Resampling unit of a pair: itself, or its VLABench scene <task>__<episode>."""
    if unit == "pair":
        return pair
    parts = pair.split("__")
    assert unit == "scene" and len(parts) >= 4, f"no scene in pair id {pair!r}"
    return "__".join(parts[:2])


def _unit_index(pairs: list[str], unit: str) -> np.ndarray:
    """(units, max pairs per unit) pair indices, -1 padded."""
    groups: dict[str, list[int]] = {}
    for i, p in enumerate(pairs):
        groups.setdefault(unit_of(p, unit), []).append(i)
    g = list(groups.values())
    idx = np.full((len(g), max(map(len, g))), -1)
    for s, members in enumerate(g):
        idx[s, : len(members)] = members
    return idx


def _resampled(k: np.ndarray, n: np.ndarray, pick: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Per draw, the mean over the picked pairs (-1 = padding) of each pair's resampled episode mean."""
    valid = pick >= 0
    j = np.where(valid, pick, 0)
    r = rng.binomial(n[j], k[j] / n[j]) / n[j]
    return (r * valid).sum(axis=(1, 2)) / valid.sum(axis=(1, 2))


def boot_mean(m: dict[str, np.ndarray], draws: int, rng: np.random.Generator,
              unit: str = "pair") -> tuple[float, float, float]:
    """Mean over pairs of per-pair means; two-level bootstrap percentile CI (units, then episodes)."""
    pairs = sorted(m)
    if not pairs:
        return (np.nan, np.nan, np.nan)
    k = np.array([m[p].sum() for p in pairs])
    n = np.array([len(m[p]) for p in pairs])
    est = float(np.mean(k / n))
    u = _unit_index(pairs, unit)
    out = _resampled(k, n, u[rng.integers(0, len(u), (draws, len(u)))], rng)
    lo, hi = np.percentile(out, [2.5, 97.5])
    return est, float(lo), float(hi)


def boot_diff(m1: dict[str, np.ndarray], m2: dict[str, np.ndarray], draws: int,
              rng: np.random.Generator, unit: str = "pair") -> tuple[float, float, float, int]:
    """Mean per-pair difference (cond1 − cond2) over the pairs both have; units resampled jointly."""
    pairs = sorted(set(m1) & set(m2))
    if not pairs:
        return (np.nan, np.nan, np.nan, 0)
    k1, n1 = np.array([m1[p].sum() for p in pairs]), np.array([len(m1[p]) for p in pairs])
    k2, n2 = np.array([m2[p].sum() for p in pairs]), np.array([len(m2[p]) for p in pairs])
    est = float(np.mean(k1 / n1 - k2 / n2))
    u = _unit_index(pairs, unit)
    pick = u[rng.integers(0, len(u), (draws, len(u)))]
    out = _resampled(k1, n1, pick, rng) - _resampled(k2, n2, pick, rng)
    lo, hi = np.percentile(out, [2.5, 97.5])
    return est, float(lo), float(hi), len(pairs)


def boot_norm(mc: dict[str, np.ndarray], mb: dict[str, np.ndarray], draws: int, rng: np.random.Generator,
              unit: str = "pair") -> tuple[float, float, float]:
    """Mean over pairs (base_B B > 0) of B(cond) / B(base_B); two-level bootstrap CI."""
    pairs = sorted(p for p in set(mc) & set(mb) if mb[p].mean() > 0)
    if not pairs:
        return (np.nan, np.nan, np.nan)
    kc, nc = np.array([mc[p].sum() for p in pairs]), np.array([len(mc[p]) for p in pairs])
    kb, nb = np.array([mb[p].sum() for p in pairs]), np.array([len(mb[p]) for p in pairs])
    est = float(np.mean((kc / nc) / (kb / nb)))
    u = _unit_index(pairs, unit)
    pick = u[rng.integers(0, len(u), (draws, len(u)))]
    valid = pick >= 0
    j = np.where(valid, pick, 0)
    rc = rng.binomial(nc[j], kc[j] / nc[j]) / nc[j]
    rb = rng.binomial(nb[j], kb[j] / nb[j]) / nb[j]
    ok = valid & (rb > 0)
    ratio = np.where(ok, rc / np.where(rb > 0, rb, 1), 0.0)
    out = ratio.sum(axis=(1, 2)) / np.maximum(ok.sum(axis=(1, 2)), 1)
    lo, hi = np.percentile(out, [2.5, 97.5])
    return est, float(lo), float(hi)


def wilcoxon_p(m1: dict[str, np.ndarray], m2: dict[str, np.ndarray], unit: str = "pair") -> float:
    from scipy.stats import wilcoxon

    pairs = sorted(set(m1) & set(m2))
    per = pd.Series({p: m1[p].mean() - m2[p].mean() for p in pairs}, dtype=float)
    d = per.groupby([unit_of(p, unit) for p in per.index]).mean().to_numpy() if len(per) else np.array([])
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
              refs: dict[str, str] | None = None, unit: str = "pair") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per (set, cond) rates with CIs; paired comparisons vs a reference condition per family."""
    rng = np.random.default_rng(SEED)
    rows = []
    for st, d in df.groupby("set"):
        base_b = pair_matrix(d, "base_B", "B")
        for c in sorted(d.cond.unique()):
            r = dict(set=st, cond=c, pairs=d[d.cond == c].pair.nunique(), eps=int((d.cond == c).sum()),
                     units=len({unit_of(p, unit) for p in d[d.cond == c].pair.unique()}))
            for cls in ("B", "A", "none"):
                est, lo, hi = boot_mean(pair_matrix(d, c, cls), draws, rng, unit)
                r |= {cls: est, f"{cls}_lo": lo, f"{cls}_hi": hi}
            mb = pair_matrix(d, c, "B")
            ratios = [mb[p].mean() / base_b[p].mean() for p in mb if p in base_b and base_b[p].mean() > 0]
            r["norm"], r["norm_lo"], r["norm_hi"] = boot_norm(mb, base_b, draws, rng, unit)
            assert not ratios or abs(r["norm"] - float(np.mean(ratios))) < 1e-12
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
                est, lo, hi, n = boot_diff(mc, mref, draws, rng, unit)
                block.append(dict(family=fam, set=st, cond=c, ref=ref, diff=est, lo=lo, hi=hi, pairs=n,
                                  p=wilcoxon_p(mc, mref, unit)))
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
    ap.add_argument("--unit", choices=["pair", "scene"], default="pair")
    a = ap.parse_args()
    from phase43_paper import LIBERO_FAMILIES, VLB_EXTRA

    df = pd.read_csv(a.episodes)
    n_err = 0
    if "error" in df:  # VLABench physics errors: excluded, as the evaluator
        bad = df.error.notna() & (df.error.astype(str).str.len() > 0)
        n_err, df = int(bad.sum()), df[~bad]
    fams = {f: LIBERO_FAMILIES[f] + VLB_EXTRA.get(f, []) for f in a.families.split(",") if f}  # absent conds skipped
    rates, comp = summarize(df, a.draws, fams, unit=a.unit)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rates.to_csv(out / "rates.csv", index=False)
    comp.to_csv(out / "comparisons.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(rates.round(3).to_string())
        if len(comp):
            print(comp.round(4).to_string())
    (out / "stats_meta.json").write_text(json.dumps(dict(draws=a.draws, seed=SEED, null_bound=NULL_BOUND, unit=a.unit,
                                                         episodes=a.episodes, error_episodes_dropped=n_err)))


if __name__ == "__main__":
    main()
