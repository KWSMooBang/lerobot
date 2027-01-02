"""T112 stage 1b tables: head-level cam1 reads (score_heads/ from `phase50_score.py score --heads`).

Per layer l and query head h, per group × phase (and all):
  sufficiency  hs_L<l>h<h>: median r, pooled r, share = pooled r(hs) / pooled r(add_L<l>)
  necessity    hn_L<l>h<h>: median r, pooled drop 1 − r(hn), share = drop(hn) / drop(minus1_L<l>)
Writes score_heads/heads.csv and heads.md.
  /workspace/VLA-eval/.venv/bin/python phase50_heads.py [--boot]

--boot (auxiliary, added after the tables were seen): episode bootstrap (2,000 draws, seed 112; episodes resampled
within help and within hurt) of each head's pooled sufficiency / necessity share at L0, L12, L14 and of the
help − hurt gap, per phase (all, pre, post) → score_heads/heads_boot.csv. Descriptive, like phase50_boot.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SD = Path(__import__("os").environ.get("P50_HEADS", "/outputs/VLA-MI/circuit_tracing/phase50_cam1win/score_heads"))
LAYERS = [0, 12, 13, 14]
NH = 8


def shares(dot: np.ndarray, den: np.ndarray, ci: dict[str, int], L: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Pooled sufficiency / necessity share from summed dot / den (last axis = condition)."""
    r = lambda c: dot[..., ci[c]] / den[..., ci[c]]  # noqa: E731
    return r(f"hs_L{L}h{h}") / r(f"add_L{L}"), (1 - r(f"hn_L{L}h{h}")) / (1 - r(f"minus1_L{L}"))


def boot(d: pd.DataFrame, draws: int = 2000) -> None:
    d = d.assign(ep=d.src + "|" + d.block + "|" + d.task.astype(str) + "|" + d.init.astype(str))
    conds = sorted(d.cond.unique())
    ci = {c: i for i, c in enumerate(conds)}
    rng = np.random.default_rng(112)
    rows = []
    for ph in ("all", "pre", "post"):
        x = d if ph == "all" else d[d.phase == ph]
        est, bs = {}, {}
        for g in ("help", "hurt"):
            a = x[x.group == g].groupby(["ep", "cond"])[["dot", "den"]].sum()
            D = a["dot"].unstack("cond").reindex(columns=conds).fillna(0).to_numpy()
            N = a["den"].unstack("cond").reindex(columns=conds).fillna(0).to_numpy()
            n = len(D)
            W = np.zeros((draws, n))
            np.add.at(W, (np.repeat(np.arange(draws), n), rng.integers(0, n, draws * n)), 1)
            est[g] = (D.sum(0), N.sum(0), n)
            bs[g] = (W @ D, W @ N)
        for L in (0, 12, 14):
            for h in range(NH):
                for k, kind in enumerate(("sufficiency", "necessity")):
                    pe = {g: shares(est[g][0], est[g][1], ci, L, h)[k] for g in est}
                    bd = {g: shares(bs[g][0], bs[g][1], ci, L, h)[k] for g in bs}
                    gap = bd["help"] - bd["hurt"]
                    q = lambda v: np.nanpercentile(v, [2.5, 97.5])  # noqa: E731
                    rows.append(dict(phase=ph, layer=L, head=h, kind=kind, help=pe["help"], help_lo=q(bd["help"])[0],
                                     help_hi=q(bd["help"])[1], hurt=pe["hurt"], hurt_lo=q(bd["hurt"])[0],
                                     hurt_hi=q(bd["hurt"])[1], gap=pe["help"] - pe["hurt"], gap_lo=q(gap)[0],
                                     gap_hi=q(gap)[1], ep_help=est["help"][2], ep_hurt=est["hurt"][2]))
    t = pd.DataFrame(rows)
    t.to_csv(SD / "heads_boot.csv", index=False, float_format="%.4f")
    big = t[(t[["help", "hurt"]].abs().max(axis=1) >= 0.15)]
    print(big.to_string(index=False, float_format=lambda v: f"{v:.2f}"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", action="store_true")
    a = ap.parse_args()
    d = pd.read_csv(SD / "frames.csv")
    d = d[d.den > 1e-6]
    if a.boot:
        boot(d)
        return
    parts = {"all": d}
    for g in ("help", "hurt"):
        parts[g] = d[d.group == g]
        for ph in ("pre", "post"):
            parts[f"{g} {ph}"] = d[(d.group == g) & (d.phase == ph)]
    rows = []
    for name, x in parts.items():
        s = x.groupby("cond")[["dot", "den"]].sum()
        pooled = s["dot"] / s["den"]
        med = x.groupby("cond").r.median()
        for L in LAYERS:
            add, m1 = pooled[f"add_L{L}"], pooled[f"minus1_L{L}"]
            for h in range(NH):
                hs, hn = pooled[f"hs_L{L}h{h}"], pooled[f"hn_L{L}h{h}"]
                rows.append(dict(part=name, layer=L, head=h, hs_median=med[f"hs_L{L}h{h}"], hs_pooled=hs,
                                 add_pooled=add, hs_share=hs / add if add else float("nan"),
                                 hn_median=med[f"hn_L{L}h{h}"], hn_drop=1 - hn, minus1_drop=1 - m1,
                                 hn_share=(1 - hn) / (1 - m1) if m1 != 1 else float("nan"),
                                 add_median=med[f"add_L{L}"], minus1_median=med[f"minus1_L{L}"], frames=len(x) // len(s)))
    t = pd.DataFrame(rows)
    t.to_csv(SD / "heads.csv", index=False, float_format="%.4f")
    out = ["# T112 stage 1b: head-level cam1 reads (stride-2 stage 0 frames)", ""]
    for part in ("all", "help", "hurt", "help pre", "help post", "hurt pre", "hurt post"):
        x = t[t.part == part]
        out += [f"## {part} ({int(x.frames.iloc[0])} frames)", "",
                "| layer | add_L (med / pooled) | sufficiency share hs / add per head h0…h7 (pooled) | "
                "minus1_L drop (pooled) | necessity share per head h0…h7 (pooled) |", "|---|---|---|---|---|"]
        for L in LAYERS:
            y = x[x.layer == L].sort_values("head")
            out.append(f"| L{L} | {y.add_median.iloc[0]:.3f} / {y.add_pooled.iloc[0]:.3f} | "
                       + " ".join(f"{v:.2f}" for v in y.hs_share) + f" | {y.minus1_drop.iloc[0]:.3f} | "
                       + " ".join(f"{v:.2f}" for v in y.hn_share) + " |")
        out.append("")
    (SD / "heads.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
