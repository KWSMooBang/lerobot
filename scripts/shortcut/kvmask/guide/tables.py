"""Markdown tables for the guidance README: PoC screen (compare_pos.csv) and PSG protocol (reach_psg.csv).
  python tables.py [--root /outputs/.../kvmask/guide/pro]   (run compare.py --csv / reach.py --csv first)"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

PAPER = {  # PSG (arXiv 2611.32206) Table 1, Succ / Reach (%)
    ("base", "PP-O"): (16.6, 22.0), ("cag", "PP-O"): (16.4, 26.6), ("psg", "PP-O"): (40.8, 52.6),
    ("base", "PP-G"): (33.2, 75.8), ("cag", "PP-G"): (26.6, 66.8), ("psg", "PP-G"): (40.8, 87.0),
    ("base", "PP-S"): (45.2, 90.0), ("cag", "PP-S"): (45.8, 90.0), ("psg", "PP-S"): (52.4, 90.0),
}  # fmt: skip
PAPER_CF_AVG = {"base": (12.3, 17.7), "cag": (17.9, 24.7), "psg": (18.2, 30.9)}  # Table 3, LIBERO-CF average Succ / Reach


def poc(root: Path) -> str:
    rows = list(csv.DictReader(open(root / "compare_pos.csv")))
    by: dict = {}
    for r in rows:
        by.setdefault(r["run"], {})[r["group"]] = r
    out = ["| 설정 | n | 성공률 % | Δ%p (base만/설정만) | McNemar p | spatial | object | goal | long |",
           "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for run, g in sorted(by.items(), key=lambda x: -float(x[1]["all"]["delta"])):
        a = g["all"]
        f = lambda k: "%+.1f" % (100 * float(g[k]["delta"])) if k in g else "-"  # noqa: E731
        out.append(f"| {run} | {a['n']} | {100 * float(a['run_succ']):.1f} | {100 * float(a['delta']):+.1f} "
                   f"({a['base_only']}/{a['run_only']}) | {float(a['p']):.2g} | {f('libero_spatial')} | "
                   f"{f('libero_object')} | {f('libero_goal')} | {f('libero_10')} |")  # fmt: skip
    return "\n".join(out)


def psg(root: Path) -> str:
    rows = list(csv.DictReader(open(root / "reach_psg.csv")))
    out = ["| 방법 | 블록 | n | Succ % | Reach % | 논문 Succ / Reach | Succ +/− vs base (p) |", "|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["block"], r["run"])):
        pp = PAPER.get((r["run"], r["block"]))
        reach = "-" if not r["reach"] else f"{100 * float(r['reach']):.1f}"
        cmp_ = f"+{r['succ_gain']}/−{r['succ_loss']} ({float(r['succ_p']):.2g})" if r.get("succ_gain") else ""
        out.append(f"| {r['run']} | {r['block']} | {r['n']} | {100 * float(r['succ']):.1f} | {reach} | "
                   f"{'%.1f / %.1f' % pp if pp else ''} | {cmp_} |")  # fmt: skip
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/outputs/VLA-activation-masking-train/kvmask/guide/pro")
    ap.add_argument("which", nargs="?", default="both", choices=("poc", "psg", "both"))
    a = ap.parse_args()
    root = Path(a.root)
    if a.which in ("poc", "both"):
        print(poc(root) + "\n")
    if a.which in ("psg", "both"):
        print(psg(root))
