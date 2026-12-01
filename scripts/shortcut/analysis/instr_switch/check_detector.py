"""Online grasp detector (bench/ours/schedule.py) vs the cand31 judge's grasp on the original A100 recordings.

The judge (cand31 _raw/scripts/judge.py) counts a grasp as a run of the same steps-file `grasped` string of ≥ 5
steps. The switch fires after the target has been in the grasp string for 5 consecutive steps. For every original
episode of the 8 candidates (cand31) and of the 5 ② training tasks (train10) this compares
  judge first-grasp start (first run ≥ 5 whose string contains the target) vs detector start (fire step − 5),
and writes detector_check.csv + a summary json into OUT.

    uv run python scripts/shortcut/analysis/instr_switch/check_detector.py OUT
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
from bench.ours.schedule import first_hold  # noqa: E402
from conditions import CANDS, DST_OBJ  # noqa: E402

RAW = Path("/outputs/VLA-shortcut-exps/experiments/libero_goal_composition/_raw/runs")
MIN_GRASP = 5


def judge_first(grasped: np.ndarray, obj: str) -> int | None:
    """Start index of the first run (same string, ≥ MIN_GRASP steps) whose string holds obj."""
    i, n = 0, len(grasped)
    while i < n:
        j = i
        while j < n and grasped[j] == grasped[i]:
            j += 1
        if grasped[i] and obj in str(grasped[i]).split("|") and j - i >= MIN_GRASP:
            return i
        i = j
    return None


def episodes(run: str, job: str) -> list[dict]:
    d = RAW / run / "jobs" / job
    return [
        json.loads(x) | {"_dir": str(d)} for x in (d / "episodes.jsonl").read_text().splitlines() if x.strip()
    ]


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    targets = {g: c[1] for g, c in CANDS.items()}
    targets |= {f"ctl_t{x - 1:02d}_train": o for x, o in DST_OBJ.items()}
    rows = []
    for e in episodes("bench-pi05lib-cand31", "ours-goal-custom-cand31") + episodes(
        "bench-pi05lib-train10", "ours-goal-custom-train10"
    ):
        obj = targets.get(e["variant"])
        if obj is None:
            continue
        g = np.load(Path(e["_dir"]) / e["steps_file"])["grasped"]
        fire = first_hold(g, obj)
        det = None if fire is None else fire - MIN_GRASP
        jf = judge_first(g, obj)
        rows.append({"variant": e["variant"], "init": e["init_idx"], "object": obj, "judge_start": jf,
                     "detector_start": det, "detector_fire_step": fire,
                     "diff": None if det is None or jf is None else det - jf})  # fmt: skip
    with open(out / "detector_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    both = [r for r in rows if r["judge_start"] is not None and r["detector_start"] is not None]
    summary = {
        "episodes": len(rows),
        "both_grasp": len(both),
        "same_start": sum(r["diff"] == 0 for r in both),
        "diff_values": sorted({r["diff"] for r in both}),
        "judge_only": sum(r["judge_start"] is not None and r["detector_start"] is None for r in rows),
        "detector_only": sum(r["judge_start"] is None and r["detector_start"] is not None for r in rows),
        "neither": sum(r["judge_start"] is None and r["detector_start"] is None for r in rows),
        "median_fire_step": float(
            np.median([r["detector_fire_step"] for r in rows if r["detector_fire_step"]])
        ),
        "examples_diff": [r for r in both if r["diff"] != 0][:10],
    }
    (out / "detector_check.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
