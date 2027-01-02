"""π0.5 (T105) rates on the Goal train pairs that T110 selected for both models.

Secondary (computed after the results): the T110 Goal train set is 30 pairs, all
inside π0.5's 88 follow pairs, so this puts π0.5 on the same pairs as the other
two models. Same statistics as phase43_stats (pairs, then binomial episodes,
10,000 draws, seed 105), main-experiment init 10-19 only.

Output: /outputs/VLA-MI/circuit_tracing/phase48_models/pi05_same_pairs.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/outputs/VLA-MI/circuit_tracing")
OUT = ROOT / "phase48_models" / "pi05_same_pairs.csv"
DRAWS = 10_000
SEED = 105

CONDS = [
    "base_A", "base_B", "kv_img", "kv_cam2", "kv_cam1", "kv_text", "nec_cam2", "nec_cam1",
    "rs_img", "rs_text", "rot_img", "kv_img_L12-15", "kv_img_ge8", "nec_img_L8-17",
    "k_img", "v_img", "pre:kv_img", "post:kv_img", "kv_img@s5-9", "kv_img@s7-9",
    "kv_img@s8-9", "kv_img@s9-9", "frzT_img_L4-7", "frzT_img_L8-11", "openT_img_L4-7",
    "frz_WA", "frz_WT", "frz_AT",
]


def main() -> None:
    sel = pd.read_csv(ROOT / "phase48_models" / "molmoact2" / "paper_episodes.csv")
    gr = pd.read_csv(ROOT / "phase48_models" / "groot" / "paper_episodes.csv")
    pairs = sorted(set(sel[sel.set == "train"].pair))
    assert pairs == sorted(set(gr[gr.set == "train"].pair)), "models differ in Goal train pairs"
    ep = pd.read_csv(ROOT / "phase43_paper" / "libero_episodes.csv")
    ep = ep[(ep.set == "train") & ep.pair.isin(pairs) & ep.init.between(10, 19)]
    rng = np.random.default_rng(SEED)
    rows = []
    for c in CONDS:
        d = ep[ep.cond == c]
        k = d.groupby("pair").cls.agg(lambda s: int((s == "B").sum()))
        n = d.groupby("pair").size()
        k, n = k.to_numpy(), n.loc[k.index].to_numpy()
        idx = rng.integers(0, len(k), (DRAWS, len(k)))
        boot = (rng.binomial(n[idx], k[idx] / n[idx]) / n[idx]).mean(1)
        rows.append(dict(cond=c, pairs=len(k), B=float(np.mean(k / n)),
                         B_lo=float(np.percentile(boot, 2.5)), B_hi=float(np.percentile(boot, 97.5))))
    pd.DataFrame(rows).to_csv(OUT, index=False, float_format="%.3f")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
