"""T112 stage 0, auxiliary (added after the main table was seen): episode-bootstrap intervals for the help − hurt gap.

Unit = episode (guide, block, task, init); episodes are resampled within help and within hurt (2,000 draws, seed
112). Per draw: median r and pooled r (Σ dot / Σ den) per group × phase, gap = help − hurt. Descriptive only (stage 0
has no test); it shows whether a gap is larger than the spread between episodes.

  /workspace/VLA-eval/.venv/bin/python phase50_boot.py [--tag ""] [--conds a,b,...]   → score[_tag]/boot_gap.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("/outputs/VLA-MI/circuit_tracing/phase50_cam1win")
DEF = ["add_L0", "add_L12", "add_L14", "minus_W0-1", "minus_W12-13", "minus_W14-15", "kow_vg_g075"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    ap.add_argument("--conds", default=",".join(DEF))
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--minq", type=int, default=0, help="drop frames with query < minq (frz_*: q = 0 is the frozen frame)")
    ap.add_argument("--out", default="boot_gap.csv")
    a = ap.parse_args()
    sd = OUT / (f"score_{a.tag}" if a.tag else "score")
    df = pd.read_csv(sd / "frames.csv")
    df = df[(df.den > 1e-6) & ((df["ref"] == "fast") | (df["cond"] == "kow_vg_g075"))]
    df = df[df.q >= a.minq]
    df["ep"] = df.src + "|" + df.block + "|" + df.task.astype(str) + "|" + df.init.astype(str)
    rng = np.random.default_rng(112)
    rows = []
    for c in a.conds.split(","):
        d = df[df.cond == c]
        for ph in ("pre", "post", "all"):
            dp = d if ph == "all" else d[d.phase == ph]
            per = {}
            for g in ("help", "hurt"):
                x = dp[dp.group == g]
                eps = x.ep.unique()
                idx = {e: np.flatnonzero(x.ep.values == e) for e in eps}
                r, dot, den = x.r.values, x["dot"].values, x["den"].values
                med, pool = [], []
                for _ in range(a.draws):
                    pick = np.concatenate([idx[e] for e in rng.choice(eps, len(eps))])
                    med.append(np.median(r[pick]))
                    pool.append(dot[pick].sum() / den[pick].sum())
                per[g] = (np.median(r), dot.sum() / den.sum(), np.array(med), np.array(pool), len(eps), len(x))
            h, u = per["help"], per["hurt"]
            for kind, i in (("median", 0), ("pooled", 1)):
                gap = h[2 + i] - u[2 + i]
                rows.append({"cond": c, "phase": ph, "stat": kind, "help": h[i], "hurt": u[i], "gap": h[i] - u[i],
                             "gap_lo": np.percentile(gap, 2.5), "gap_hi": np.percentile(gap, 97.5),
                             "help_eps": h[4], "hurt_eps": u[4], "help_frames": h[5], "hurt_frames": u[5]})
    t = pd.DataFrame(rows)
    t.to_csv(sd / a.out, index=False, float_format="%.3f")
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
