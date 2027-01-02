"""T112 stage 0 figure: median r per expert layer (add_L), per left-out window (minus_W), and ko_img's cam1 attention
mass per layer; help vs hurt, pre vs post grasp.

  /workspace/VLA-eval/.venv/bin/python phase50_fig.py [--tag ""]   → score[_tag]/fig_layers.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path("/outputs/VLA-MI/circuit_tracing/phase50_cam1win")
COL = {"help": "#257de0", "hurt": "#f47230"}  # categorical slots 1, 2 (validated reference palette)
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    sd = OUT / (f"score_{a.tag}" if a.tag else "score")
    df = pd.read_csv(sd / "frames.csv")
    df = df[(df.den > 1e-6) & (df["ref"] == "fast")]
    med = df.groupby(["cond", "group", "phase"]).r.median()
    n = df[df.cond == "ko_img"].groupby(["group", "phase"]).size()
    att = pd.read_csv(sd / "attn_mass.csv") if (sd / "attn_mass.csv").exists() else None
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                         "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False})
    rows = 3 if att is not None else 2
    fig, ax = plt.subplots(rows, 2, figsize=(10, 3.0 * rows), sharex="row", sharey="row")
    wins = [f"{2 * w}-{2 * w + 1}" for w in range(9)]
    for j, ph in enumerate(("pre", "post")):
        for grp in ("help", "hurt"):
            lab = f"{grp} ({n.get((grp, ph), 0)} frames)"
            y = [med.get((f"add_L{i}", grp, ph)) for i in range(18)]
            ax[0, j].plot(range(18), y, "-o", color=COL[grp], lw=2, ms=4, label=lab)
            y = [med.get((f"minus_W{w}", grp, ph)) for w in wins]
            ax[1, j].plot(range(9), y, "-o", color=COL[grp], lw=2, ms=4, label=lab)
            if att is not None:
                r = att[(att.guide == "ko_img") & (att.group == grp) & (att.phase == ph)]
                if len(r):
                    ax[2, j].plot(range(18), [float(r[f"cam1_L{i}"].iloc[0]) for i in range(18)], "-o",
                                  color=COL[grp], lw=2, ms=4, label=f"{grp} cam1")
                    ax[2, j].plot(range(18), [float(r[f"cam2_L{i}"].iloc[0]) for i in range(18)], "--",
                                  color=COL[grp], lw=1.2, label=f"{grp} cam2")
        ax[0, j].set_title(f"{ph}-grasp frames", color=TXT, fontsize=10)
        ax[0, j].axhline(0, color=TXT2, lw=0.8)
        ax[1, j].axhline(1, color=TXT2, lw=0.8)
        ax[0, j].set_xticks(range(18))
        ax[1, j].set_xticks(range(9), wins)
        ax[0, j].set_xlabel("expert layer where cam1 is read (only there)")
        ax[1, j].set_xlabel("expert layers where cam1 is NOT read (read everywhere else)")
        if att is not None:
            ax[2, j].set_xticks(range(18))
            ax[2, j].set_xlabel("expert layer")
        for i in range(rows):
            ax[i, j].grid(axis="y", color=GRID, lw=0.6)
            ax[i, j].set_axisbelow(True)
    ax[0, 0].set_ylabel("median r  (0 = ko_wall, 1 = ko_img)")
    ax[1, 0].set_ylabel("median r")
    if att is not None:
        ax[2, 0].set_ylabel("attention mass under ko_img")
        ax[2, 1].legend(frameon=False, fontsize=8, ncol=2)
    ax[0, 0].legend(frameon=False, fontsize=8)
    ax[0, 1].legend(frameon=False, fontsize=8)
    fig.suptitle("π0.5 LIBERO(-PRO): where the expert's agentview (cam1) read moves actions toward ko_img",
                 color=TXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(sd / "fig_layers.png", dpi=150, facecolor="white")
    print(sd / "fig_layers.png")


if __name__ == "__main__":
    main()
