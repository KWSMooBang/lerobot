"""T112 stage 1, auxiliary (added after the summary was seen): episode bootstrap of the position
(succ cond − ko_wall) / (ko_img − ko_wall) per group and of its help − hurt gap; also ko_img − ko_wall itself.

Unit = (block, task, start), resampled within help and within hurt (2,000 draws, seed 112), the same draw for every
condition. Descriptive.
  /workspace/VLA-eval/.venv/bin/python stage1_boot.py   → stage1/position_boot.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

S1 = Path("/outputs/VLA-MI/circuit_tracing/phase50_cam1win/stage1")


def main() -> None:
    d = pd.read_csv(S1 / "pairs.csv")
    rng = np.random.default_rng(112)
    conds = list(dict.fromkeys(d.cond))
    rows = []
    idx = {}
    for g in ("help", "hurt"):
        u = d[(d.group == g) & (d.cond == conds[0])][["block", "task", "start"]].apply(tuple, axis=1).tolist()
        idx[g] = (u, rng.integers(0, len(u), size=(2000, len(u))))
    for c in conds:
        est, draws = {}, {}
        for g in ("help", "hurt"):
            x = d[(d.group == g) & (d.cond == c)].set_index(["block", "task", "start"]).loc[idx[g][0]]
            s, w, i = (x[k].to_numpy(float) for k in ("succ", "succ_wall", "succ_img"))
            est[g] = (s.sum() - w.sum()) / (i.sum() - w.sum())
            dr = idx[g][1]
            draws[g] = (s[dr].sum(1) - w[dr].sum(1)) / (i[dr].sum(1) - w[dr].sum(1))
            rows.append(dict(cond=c, what=f"position {g}", est=est[g], lo=np.percentile(draws[g], 2.5),
                             hi=np.percentile(draws[g], 97.5), n=len(s), succ=int(s.sum()), ko_wall=int(w.sum()),
                             ko_img=int(i.sum())))
        gap = draws["help"] - draws["hurt"]
        rows.append(dict(cond=c, what="position help − hurt", est=est["help"] - est["hurt"],
                         lo=np.percentile(gap, 2.5), hi=np.percentile(gap, 97.5)))
    t = pd.DataFrame(rows)
    t.to_csv(S1 / "position_boot.csv", index=False, float_format="%.3f")
    print(t.round(2).to_string())


if __name__ == "__main__":
    main()
