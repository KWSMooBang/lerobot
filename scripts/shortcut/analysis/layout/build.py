"""T044: layout BDDLs, shared init states and the 16 × 41 variant YAMLs (CPU).

    uv run python scripts/shortcut/analysis/layout/build.py --root <out>/_raw [--layouts P01,N4] [--workers 8]

Writes
  <root>/layouts/<L>/{<L>.bddl, init_states.npy, layout.json}   (not for L00: original init files)
  <root>/variants/libero_goal/<L>_<task>.yaml                    task = t01 … t10 (training), g01 … g31 (cand31)
Then: scripts/shortcut/variants/sc-variants build|check --suite libero_goal --variants-dir <root>/variants
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

CAND_DIR = Path(
    "/outputs/VLA-shortcut-exps/experiments/libero_goal_composition/_raw/variants/libero_goal"
)
CANDS = [f"g{i:02d}" for i in range(1, 32)]
FIXTURE_CANDS = {"g06", "g30"}  # start state edited on top of the layout (top drawer open / stove on)
# P09: the human asked for ~5 cm to image right (-y) after the swap; at the cheese spot the stove's footprint
# already overlaps the plate and the bowl by ~2 cm, and every -y shift up to 15 cm makes it worse, so the stove
# moves 5 cm to image LEFT (+y), the smallest shift that clears its neighbours (preview note; human to confirm).
P09_SHIFT = (0.0, +0.05)
# overlap fixes: smallest shift (1 cm grid, 1.5 cm clearance between footprints, on the table) found by
# fit.py on the first sampling pass
ADJUST: dict[str, dict[str, tuple[float, float]]] = {
    # at the stove's spot the cabinet hangs 4 cm over the robot-side edge; stove 4 cm up (human, preview round 1)
    "P04": {"cabinet": (0.05, 0.0), "stove": (-0.04, 0.0)},
    "P06": {"plate": (-0.05, 0.05)},  # human: plate half hidden behind the bowl → up-left
    "N1": {"wine bottle": (0.0, 0.04)},  # human: a little left
    "N2": {"bowl": (0.04, 0.04)},  # human: a little down-left
    "N3": {"plate": (0.02, 0.0)},  # at 10 cm the plate rim touches the cheese in 29 / 40 samples
    # overlaps the plate (+3 cm left); human: stove and cheese up together, cheese stays in front of the stove
    "N4": {"stove": (-0.04, 0.03), "cream cheese": (-0.04, 0.0)},
    "N5": {"cabinet": (0.0, 0.06)},  # overlaps the plate and the bowl
    "N6": {"wine rack": (0.0, 0.08)},  # overlaps the plate and the bowl
}


def train_tasks() -> list[dict[str, Any]]:
    from variants.bddl_io import Problem
    from variants.generate import suite_tasks

    out = []
    for t in suite_tasks("libero_goal"):
        out.append(
            {
                "key": f"t{t['task_id'] + 1:02d}",
                "base_task": t["task_id"],
                "instruction": t["language"],
                "goal": [" ".join(g) for g in Problem.read(t["bddl"]).goal],
            }
        )
    return out


def cand_tasks() -> list[dict[str, Any]]:
    out = []
    for c in CANDS:
        d = yaml.safe_load((CAND_DIR / f"{c}.yaml").read_text())
        out.append(
            {
                "key": c,
                "base_task": int(d["base_task"]),
                "instruction": d["instruction"],
                "goal": list(d["goal"]),
                "fixture_state": (d.get("scene") or {}).get("fixture_state") or {},
                "init": d.get("init", "keep"),
            }
        )
    return out


def all_tasks() -> list[dict[str, Any]]:
    return train_tasks() + cand_tasks()


def goals_of(tasks: list[dict[str, Any]]) -> dict[str, list[list[str]]]:
    from variants.bddl_io import parse_predicate

    return {t["key"]: [parse_predicate(g) for g in t["goal"]] for t in tasks}


def _sample_job(job: dict[str, Any]) -> dict[str, Any]:
    import scene

    lay = job["layout"]
    res = scene.sample_layout(lay, job["bddl"], job["goals"], set(FIXTURE_CANDS), n_keep=10)
    out = Path(job["dir"])
    kept = res["kept"]
    if len(kept) == 10:
        with open(out / "init_states.npy", "wb") as f:
            np.save(f, np.stack([c["state"] for c in kept]).astype(np.float64), allow_pickle=False)
    meta = {
        "layout": {k: v for k, v in lay.items()},
        "bddl": f"{lay['id']}.bddl",
        "region_changes": job["region_changes"],
        "seeds": [c["seed"] for c in kept],
        "n_kept": len(kept),
        "n_scanned": res["n_scanned"],
        "always_true_goals": res["always_true"],
        "poses": [c["poses"] for c in kept],
        "goals_true_in_kept": [c["true"] for c in kept],
        "dropped": res["dropped"],
    }
    (out / "layout.json").write_text(json.dumps(meta, indent=1) + "\n")
    return {"id": lay["id"], "n_kept": len(kept), "n_scanned": res["n_scanned"], "always": res["always_true"],
            "drop_reasons": _reasons(res["dropped"])}  # fmt: skip


def _reasons(dropped: list[dict[str, Any]]) -> dict[str, int]:
    c: dict[str, int] = {}
    for d in dropped:
        for w in d["why"]:
            k = w.split(":")[0] if not w.startswith("contact") else w
            k = k if not w.startswith("goal") else w
            c[k] = c.get(k, 0) + 1
    return dict(sorted(c.items(), key=lambda x: -x[1]))


def write_variants(root: Path, lays: dict[str, dict[str, Any]], tasks: list[dict[str, Any]]) -> list[str]:
    vdir = root / "variants" / "libero_goal"
    vdir.mkdir(parents=True, exist_ok=True)
    ids = []
    for lid, lay in lays.items():
        for t in tasks:
            vid = f"{lid}_{t['key']}"
            d: dict[str, Any] = {
                "suite": "libero_goal",
                "base_task": t["base_task"],
                "id": vid,
                "instruction": t["instruction"],
                "goal": t["goal"],
                "group": f"layout-{lid}",
                "pair": t["key"],
                "notes": f"T044 layout {lid} ({lay['title']}) × {t['key']}",
            }
            scene_edits: dict[str, Any] = {}
            if lid == "L00":
                # original layout: the original init files 0–9, as the original runs (train10 / cand31)
                if t.get("fixture_state"):
                    scene_edits["fixture_state"] = t["fixture_state"]
                d["init"] = t.get("init", "keep")
            else:
                scene_edits["regions"] = lay["region_edits"]
                if t.get("fixture_state"):
                    scene_edits["fixture_state"] = t["fixture_state"]
                d["init"] = {"file": f"../../layouts/{lid}/init_states.npy"}
            if scene_edits:
                d["scene"] = scene_edits
            text = f"# T044 layout {lid}: {lay['title']} — {t['key']} (generated by analysis/layout/build.py)\n"
            text += yaml.safe_dump(d, sort_keys=False, allow_unicode=True)
            p = vdir / f"{vid}.yaml"
            if not p.exists() or p.read_text() != text:
                p.write_text(text)
            ids.append(vid)
    return ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--layouts", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-sample", action="store_true")
    args = ap.parse_args()

    import scene
    from layouts import layouts

    root = Path(args.root)
    lays = layouts(P09_SHIFT, ADJUST)
    sel = [x for x in (args.layouts or "").split(",") if x] or list(lays)
    tasks = all_tasks()
    goals = goals_of(tasks)
    jobs = []
    for lid in sel:
        lay = lays[lid]
        if lid == "L00":
            continue
        d = root / "layouts" / lid
        d.mkdir(parents=True, exist_ok=True)
        p, changes = scene.layout_problem(lay)
        (d / f"{lid}.bddl").write_text(p.text())
        jobs.append({"layout": lay, "bddl": str(d / f"{lid}.bddl"), "dir": str(d), "goals": goals,
                     "region_changes": changes})  # fmt: skip
    if not args.skip_sample and jobs:
        with mp.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
            for r in pool.imap_unordered(_sample_job, jobs):
                print(json.dumps(r), flush=True)
    ids = write_variants(root, {k: lays[k] for k in sel}, tasks)
    print(f"[variants] {len(ids)} YAMLs in {root / 'variants' / 'libero_goal'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
