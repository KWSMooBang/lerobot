"""T112 stage 0 tables for the README, from phase50_score.py's outputs.

  /workspace/VLA-eval/.venv/bin/python phase50_tables.py [--tag ""]

Writes score[_tag]/tables.md:
  1. median r per condition, help / hurt × pre / post / all, and the help − hurt gap (the request's question:
     which layers move help frames toward ko_img without moving hurt frames);
  2. the same per task (median over the task's frames), for the add_L / minus_W conditions;
  3. cam1 / cam2 expert attention mass per layer under ko_img and ko_wall (attn_mass.csv), pre / post.
Frames with ‖a_ko_img − a_ko_wall‖² ≤ 1e-6 are left out (as in summary).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

OUT = Path("/outputs/VLA-MI/circuit_tracing/phase50_cam1win")
ALL = list(range(18))
ORDER = (["ko_wall", "ko_img", "kow_vg_g075"] + [f"add_L{i}" for i in ALL]
         + [f"minus_W{2 * w}-{2 * w + 1}" for w in range(9)])


def md(df: pd.DataFrame, fmt: str = "{:.2f}") -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for i, r in df.iterrows():
        lines.append("| " + " | ".join([str(i)] + [fmt.format(v) if pd.notna(v) else "–" for v in r]) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    sd = OUT / (f"score_{a.tag}" if a.tag else "score")
    df = pd.read_csv(sd / "frames.csv")
    df = df[df.den > 1e-6]
    # kow_vg_g075 uses guide_hooks' reference, everything else the fast path's
    df = df[(df["ref"] == "fast") | (df["cond"] == "kow_vg_g075")] if "ref" in df else df
    conds = [c for c in ORDER if c in set(df.cond)] + sorted(set(df.cond) - set(ORDER))
    out = []
    nfr = df[df.cond == "ko_img"].groupby(["group", "phase"]).size()
    out.append("## Frames\n")
    out.append(md(nfr.unstack("phase").rename_axis("group"), "{:.0f}"))
    # 1. median r, help / hurt × phase, gap
    t = {}
    for (g, ph), d in df.groupby(["group", "phase"]):
        t[f"{g} {ph}"] = d.groupby("cond").r.median()
    for g, d in df.groupby("group"):
        t[f"{g} all"] = d.groupby("cond").r.median()
    w = pd.DataFrame(t).reindex(conds)
    for ph in ("pre", "post", "all"):
        w[f"gap {ph}"] = w[f"help {ph}"] - w[f"hurt {ph}"]
    w = w[[f"{g} {ph}" for g in ("help", "hurt") for ph in ("pre", "post", "all")]
          + [f"gap {ph}" for ph in ("pre", "post", "all")]].rename_axis("condition")
    out.append("\n## 1. Median r (help / hurt × grasp phase), gap = help − hurt\n")
    out.append(md(w))
    # pooled r as a check on the medians
    p = {}
    for (g, ph), d in df.groupby(["group", "phase"]):
        s = d.groupby("cond")[["dot", "den"]].sum()
        p[f"{g} {ph}"] = s["dot"] / s["den"]
    pw = pd.DataFrame(p).reindex(conds).rename_axis("condition")
    out.append("\n### Pooled r = Σ dot / Σ den (dominated by frames with a large ko_img − ko_wall gap)\n")
    out.append(md(pw))
    # 2. per task
    df["unit"] = df.group.str[:4] + " " + df.block + " t" + df.task.astype(str)
    for ph in ("pre", "post"):
        d = df[df.phase == ph]
        tt = d.pivot_table(index="cond", columns="unit", values="r", aggfunc="median").reindex(
            [c for c in conds if c.startswith(("add_L", "minus_W", "ko_", "frz_", "mB_"))])
        n = d[d.cond == "ko_img"].groupby("unit").size()
        tt.columns = [f"{c} ({n.get(c, 0)})" for c in tt.columns]
        out.append(f"\n## 2. Median r per task, {ph}-grasp frames (frames in brackets)\n")
        out.append(md(tt.rename_axis("condition")))
    # 3. attention mass
    am = sd / "attn_mass.csv"
    if am.exists():
        m = pd.read_csv(am)
        for reg in ("cam1", "cam2"):
            rows = {}
            for _, r in m.iterrows():
                rows[f"{r['guide']} {r['group']} {r['phase']}"] = [r[f"{reg}_L{i}"] for i in ALL]
            mm = pd.DataFrame(rows, index=[f"L{i}" for i in ALL]).T.rename_axis("guide group phase")
            out.append(f"\n## 3. Expert attention mass on {reg} per layer (action rows, share of all columns)\n")
            out.append(md(mm, "{:.3f}"))
    (sd / "tables.md").write_text("\n".join(out) + "\n")
    print("\n".join(out[:4]))


if __name__ == "__main__":
    main()
