"""T112 stage 1 summary: success / reach per condition vs the formal ko_wall and ko_img runs on the same episodes.

Reach = VLA-eval kvmask/guide/reach.py `load()` / `reached()` (PSG reach-2), imported read-only; exact McNemar from
the same file. For CF blocks also `training_condition_met` (the training-time behaviour happened instead).

  /workspace/VLA-eval/.venv/bin/python stage1_summary.py   → stage1/summary.md, stage1/summary.csv, stage1/pairs.csv
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/workspace/VLA-eval/scripts/shortcut/kvmask/guide")
from reach import load, mcnemar  # noqa: E402  (VLA-eval's, read-only)

S1 = Path("/outputs/VLA-MI/circuit_tracing/phase50_cam1win/stage1")
FORMAL = Path("/outputs/VLA-activation-masking-train/kvmask/guide/pro/runs")
BASE = {"ko_wall": ["psg-ko_wall", "psgcf-ko_wall"], "ko_img": ["psg-ko_img", "psg2-ko_img", "psgcf-ko_img"]}
CONDS = ["c1_L12-13", "c2_minus12-13", "c3_L14", "c4_L12-14"]
HELP = {("CF-S", 12), ("L-L", 9), ("L-L", 8), ("PP-G", 9), ("PT-G", 2), ("PT-G", 7), ("PP-G", 8)}
HURT = {("PP-O", 0), ("PP-O", 7), ("CF-O", 8), ("CF-O", 6), ("PP-O", 8)}
STARTS = range(25)


def group(k: tuple) -> str | None:
    bt = (k[0], int(k[1]))
    return "help" if bt in HELP else "hurt" if bt in HURT else None


def main() -> None:
    base = {}
    for g, runs in BASE.items():
        d = {}
        for r in runs:
            d.update(load(FORMAL / r))
        base[g] = {k: v for k, v in d.items() if group(k) and int(k[2]) in STARTS}
    runs = {c: load(S1 / "runs" / f"s1-{c}") for c in CONDS if (S1 / "runs" / f"s1-{c}").exists()}
    rows, pairs = [], []
    lines = ["# T112 stage 1: closed-loop success / reach (starts 0–24)", ""]
    for c, d in runs.items():
        d = {k: v for k, v in d.items() if group(k) and int(k[2]) in STARTS}
        lines += [f"## {c} ({len(d)} episodes)", "",
                  "| unit | n | succ cond | ko_wall | ko_img | vs ko_wall +/− (p) | vs ko_img +/− (p) | position | "
                  "reach cond | ko_wall | ko_img | train (CF) cond / wall / img |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        units = defaultdict(list)
        for k in d:
            units[group(k)].append(k)
            units[f"{group(k)} {k[0]} t{k[1]}"].append(k)
        for u in sorted(units, key=lambda s: (s.split()[0], len(s.split()) > 1, s)):
            ks = [k for k in units[u] if k in base["ko_wall"] and k in base["ko_img"]]
            n = len(ks)
            sc = sum(d[k]["succ"] for k in ks)
            sw = sum(base["ko_wall"][k]["succ"] for k in ks)
            si = sum(base["ko_img"][k]["succ"] for k in ks)
            st = {}
            for b in ("ko_wall", "ko_img"):
                gain = sum(d[k]["succ"] and not base[b][k]["succ"] for k in ks)
                loss = sum(base[b][k]["succ"] and not d[k]["succ"] for k in ks)
                st[b] = (gain, loss, mcnemar(gain, loss))
            pos = (sc - sw) / (si - sw) if si != sw else float("nan")
            rch = [(d[k]["reach"], base["ko_wall"][k]["reach"], base["ko_img"][k]["reach"]) for k in ks]
            rch = [r for r in rch if None not in r]
            rc, rw, ri = (sum(r[i] for r in rch) for i in range(3))
            tr = [(d[k]["train"], base["ko_wall"][k]["train"], base["ko_img"][k]["train"]) for k in ks]
            tr = [t for t in tr if None not in t]
            trs = "/".join(str(sum(t[i] for t in tr)) for i in range(3)) if tr else "–"
            rows.append(dict(cond=c, unit=u, n=n, succ=sc, ko_wall=sw, ko_img=si,
                             gain_w=st["ko_wall"][0], loss_w=st["ko_wall"][1], p_w=st["ko_wall"][2],
                             gain_i=st["ko_img"][0], loss_i=st["ko_img"][1], p_i=st["ko_img"][2], position=pos,
                             reach_n=len(rch), reach=rc, reach_wall=rw, reach_img=ri, train=trs))
            b = "**" if len(u.split()) == 1 else ""
            lines.append(f"| {b}{u}{b} | {n} | {sc} | {sw} | {si} | +{st['ko_wall'][0]}/−{st['ko_wall'][1]} "
                         f"({st['ko_wall'][2]:.3g}) | +{st['ko_img'][0]}/−{st['ko_img'][1]} ({st['ko_img'][2]:.3g}) | "
                         f"{pos:.2f} | {rc}/{len(rch)} | {rw} | {ri} | {trs} |")
        lines.append("")
        for k in sorted(d):
            if k in base["ko_wall"] and k in base["ko_img"]:
                pairs.append(dict(cond=c, block=k[0], task=k[1], start=k[2], group=group(k), succ=int(d[k]["succ"]),
                                  succ_wall=int(base["ko_wall"][k]["succ"]), succ_img=int(base["ko_img"][k]["succ"]),
                                  reach=d[k]["reach"], reach_wall=base["ko_wall"][k]["reach"],
                                  reach_img=base["ko_img"][k]["reach"], train=d[k]["train"]))
    lines += ["position = (succ cond − ko_wall) / (ko_img − ko_wall): 0 = ko_wall, 1 = ko_img (from counts).",
              "McNemar: exact, paired on the same (block, task, start); no multiple-comparison correction.", ""]
    (S1 / "summary.md").write_text("\n".join(lines))
    for name, data in (("summary.csv", rows), ("pairs.csv", pairs)):
        if data:
            with open(S1 / name, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
