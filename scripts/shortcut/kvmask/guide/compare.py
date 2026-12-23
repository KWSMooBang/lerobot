"""Paired success of guidance runs vs base on LIBERO-PRO position: per suite x level, discordant pairs, exact McNemar p.
  python compare.py [--out-root DIR] [--base base] [--csv out.csv]"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path


def load(run: Path) -> dict:
    out = {}
    for f in run.glob("jobs/*/episodes.jsonl"):
        for line in f.read_text().splitlines():
            d = json.loads(line)
            out[(d["suite"], d["level"], d["task_id"], d["init_idx"])] = bool(d["success"])
    return out


def mcnemar(b: int, c: int) -> float:
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="/outputs/VLA-activation-masking-train/kvmask/guide/pro")
    ap.add_argument("--base", default="base")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    root = Path(a.out_root) / "runs"
    base = load(root / f"pos-{a.base}")
    groups = lambda k: [("all",), (k[0],), (k[0], k[1])] if k[0] == "libero_object" else [("all",), (k[0],)]
    rows = []
    for run in sorted(root.glob("pos-*")):
        name = run.name[4:]
        ep = load(run)
        keys = [k for k in ep if k in base]
        stats: dict = {}
        for k in keys:
            for g in groups(k):
                s = stats.setdefault(g, [0, 0, 0, 0])  # n, base succ, run succ, (b: base only), c: run only
                s[0] += 1
                s[1] += base[k]
                s[2] += ep[k]
                s[3] += base[k] and not ep[k]
        for g, (n, sb, sr, b) in sorted(stats.items()):
            c = sr - (sb - b)
            rows.append(dict(run=name, group="/".join(g), n=n, base=sb / n, run_succ=sr / n, delta=(sr - sb) / n,
                             base_only=b, run_only=c, p=mcnemar(b, c)))
    for r in rows:
        if r["group"] == "all" or "--" not in r["group"]:
            print(f"{r['run']:10s} {r['group']:22s} n={r['n']:4d} base {r['base']:.3f} run {r['run_succ']:.3f} "
                  f"Δ {r['delta']:+.3f} ({r['base_only']}/{r['run_only']}) p={r['p']:.3f}")
    if a.csv:
        import csv
        with open(a.csv, "w") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
