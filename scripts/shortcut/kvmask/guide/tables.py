"""Markdown tables for the guidance README: PoC screen (compare_pos.csv) and PSG protocol (reach_psg.csv).
  python tables.py [--root /outputs/.../kvmask/guide/pro]   (run compare.py --csv / reach.py --csv first)"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

CSV = "reach_psg.csv"  # --csv: e.g. reach_psg_heldout.csv (reach.py --starts 5-49)
PAPER = {  # PSG (arXiv 2611.32206) Table 1, Succ / Reach (%)
    ("base", "PP-O"): (16.6, 22.0), ("cag", "PP-O"): (16.4, 26.6), ("psg", "PP-O"): (40.8, 52.6),
    ("base", "PP-G"): (33.2, 75.8), ("cag", "PP-G"): (26.6, 66.8), ("psg", "PP-G"): (40.8, 87.0),
    ("base", "PP-S"): (45.2, 90.0), ("cag", "PP-S"): (45.8, 90.0), ("psg", "PP-S"): (52.4, 90.0),
}  # fmt: skip
PAPER_CF_AVG = {"base": (12.3, 17.7), "cag": (17.9, 24.7), "psg": (18.2, 30.9)}  # Table 3, LIBERO-CF average Succ / Reach
PAPER.update({  # Table 3 per subset, Succ / Reach
    ("base", "CF-S"): (24.7, 30.3), ("cag", "CF-S"): (34.5, 41.9), ("psg", "CF-S"): (30.9, 38.8),
    ("base", "CF-O"): (5.6, 7.4), ("cag", "CF-O"): (8.4, 13.6), ("psg", "CF-O"): (12.8, 28.4),
    ("base", "CF-OOD"): (6.5, 15.5), ("cag", "CF-OOD"): (10.8, 18.7), ("psg", "CF-OOD"): (10.8, 25.5),
    ("base", "PL"): (85.8, 94.5), ("cag", "PL"): (75.9, 94.6), ("psg", "PL"): (82.5, 93.7),  # Table 1 Layout
    # Table 1 π0 row (openpi pi0_libero; LIBERO average as reported by openpi)
    ("pi0", "PP-O"): (0.2, 0.0), ("pi0", "PP-G"): (14.0, 22.8), ("pi0", "PP-S"): (8.4, 90.0), ("pi0", "PL"): (76.9, 90.4),
})  # fmt: skip
# Table 1 aggregate columns, Succ / Reach (LIBERO: Succ only); Position Avg = mean of PP-O/G/S, Task Avg of PT-*
PAPER_T1 = {
    "base": {"L": (96.7, None), "PP": (31.7, 62.6), "PT": (29.6, 44.6)},
    "cag": {"L": (87.7, None), "PP": (29.6, 61.1), "PT": (32.1, 47.7)},
    "psg": {"L": (95.2, None), "PP": (44.7, 76.5), "PT": (34.3, 50.4)},
    "pi0": {"L": (94.2, None), "PP": (7.5, 37.6), "PT": (24.7, 33.0)},
}
T1_GROUPS = {"L": ("L-S", "L-O", "L-G", "L-L"), "PP": ("PP-O", "PP-G", "PP-S"), "PT": ("PT-O", "PT-G", "PT-S")}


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
    rows = list(csv.DictReader(open(root / CSV)))
    out = ["| 방법 | 블록 | n | Succ % | Reach % | 논문 Succ / Reach | Succ +/− vs base (p) |", "|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["block"], r["run"])):
        pp = PAPER.get((r["run"], r["block"]))
        reach = "-" if not r["reach"] else f"{100 * float(r['reach']):.1f}"
        cmp_ = f"+{r['succ_gain']}/−{r['succ_loss']} ({float(r['succ_p']):.2g})" if r.get("succ_gain") else ""
        out.append(f"| {r['run']} | {r['block']} | {r['n']} | {100 * float(r['succ']):.1f} | {reach} | "
                   f"{'%.1f / %.1f' % pp if pp else ''} | {cmp_} |")  # fmt: skip
    return "\n".join(out)


def _cells(root: Path) -> dict:
    """(run, block) -> (succ %, reach % or None, n) from reach_psg.csv."""
    out = {}
    for r in csv.DictReader(open(root / CSV)):
        out[(r["run"], r["block"])] = (100 * float(r["succ"]), 100 * float(r["reach"]) if r["reach"] else None, int(r["n"]))
    return out


def _fmt(sr: tuple | None, reach: bool = True) -> str:
    if sr is None:
        return "-"
    s, r = sr[0], sr[1]
    return f"{s:.1f}" if not reach or r is None else f"{r:.1f} / {s:.1f}"


def _avg(cells: dict, run: str, blocks: tuple) -> tuple | None:
    got = [cells.get((run, b)) for b in blocks]
    if any(g is None for g in got):
        return None
    reach = None if any(g[1] is None for g in got) else sum(g[1] for g in got) / len(got)
    return (sum(g[0] for g in got) / len(got), reach)


def table1(root: Path) -> str:
    """Paper Table 1 layout: LIBERO Avg Succ | Position O, G, S, Avg | Task Avg | Layout (Reach / Succ); paper value below."""
    cells = _cells(root)
    order = ("pi0", "base", "cag", "psg", "cflow", "wback")
    runs = sorted({r for r, _ in cells}, key=lambda r: (r not in order, order.index(r) if r in order else 0, r))
    out = ["| 방법 | LIBERO Succ | PP-O R/S | PP-G R/S | PP-S R/S | Position Avg R/S | Task Avg R/S | Layout R/S |",
           "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for run in runs:
        row = [_fmt(_avg(cells, run, T1_GROUPS["L"]), reach=False)]
        row += [_fmt(cells.get((run, b))) for b in T1_GROUPS["PP"]]
        row += [_fmt(_avg(cells, run, T1_GROUPS["PP"])), _fmt(_avg(cells, run, T1_GROUPS["PT"])), _fmt(cells.get((run, "PL")))]
        out.append(f"| {run} | " + " | ".join(row) + " |")
        if run in PAPER_T1:
            pt, P = PAPER_T1[run], lambda b: PAPER.get((run, b))  # noqa: E731
            prow = [f"{pt['L'][0]:.1f}"] + [_fmt(P(b)) for b in T1_GROUPS["PP"]]
            prow += [_fmt(pt["PP"]), _fmt(pt["PT"]), _fmt(P("PL"))]
            out.append(f"| ↳ 논문 | " + " | ".join(prow) + " |")
    return "\n".join(out)


def table3(root: Path) -> str:
    """Paper Table 3 layout: LIBERO-CF Spatial | Object | OOD | Avg (Reach / Succ); paper value below."""
    cells = _cells(root)
    bl = ("CF-S", "CF-O", "CF-OOD")
    runs = sorted({r for r, b in cells if b in bl})
    out = ["| 방법 | CF-S R/S | CF-O R/S | CF-OOD R/S | Avg R/S |", "|---|---|---|---|---|"]
    for run in runs:
        out.append(f"| {run} | " + " | ".join([_fmt(cells.get((run, b))) for b in bl] + [_fmt(_avg(cells, run, bl))]) + " |")
        if run in PAPER_CF_AVG:
            out.append("| ↳ 논문 | " + " | ".join([_fmt(PAPER.get((run, b))) for b in bl] + [_fmt(PAPER_CF_AVG[run])]) + " |")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/outputs/VLA-activation-masking-train/kvmask/guide/pro")
    ap.add_argument("which", nargs="?", default="both", choices=("poc", "psg", "t1", "t3", "both"))
    ap.add_argument("--csv", default=CSV, help="reach.py --csv output under --root (held-out: reach_psg_heldout.csv)")
    a = ap.parse_args()
    CSV = a.csv
    root = Path(a.root)
    if a.which in ("poc", "both"):
        print(poc(root) + "\n")
    if a.which in ("psg", "both"):
        print(psg(root))
    if a.which == "t1":
        print(table1(root))
    if a.which == "t3":
        print(table3(root))
