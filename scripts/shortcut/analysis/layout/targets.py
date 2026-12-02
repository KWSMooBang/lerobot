"""T044: where every object and goal site is at t = 0 (after the eval settle) in each layout × init (CPU).

    uv run python scripts/shortcut/analysis/layout/targets.py --root <exp>/_raw  → <root>/targets.json

{layout: {init: {name: [x, y, z]}}} in the table frame (world − workspace offset); L00 per base task
("L00/t<k>"), since the original runs use each task's own init file. `orig` = the L00 mean over task 8's inits 0–9
(the "original location" of everything).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from variants.generate import control_env, eval_settle, load_init_states, suite_tasks  # noqa: E402

LAYS = ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08", "P09", "N1", "N2", "N3", "N4", "N5", "N6"]


def snapshot(e) -> dict[str, list[float]]:
    off = np.asarray(e.workspace_offset, dtype=np.float64)
    out = {}
    for name, bid in e.obj_body_id.items():
        out[name] = (np.array(e.sim.data.body_xpos[bid]) - off).round(4).tolist()
    for k in e.object_sites_dict:
        try:
            out[k] = (np.array(e.sim.data.get_site_xpos(k)) - off).round(4).tolist()
        except Exception:  # noqa: BLE001  (TargetZone without a MuJoCo site)
            pass
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    args = ap.parse_args()
    root = Path(args.root)
    res: dict[str, dict[str, dict[str, list[float]]]] = {}
    for t in suite_tasks("libero_goal"):
        env = control_env(t["bddl"])
        st = load_init_states(t["init_file"])
        res[f"L00/t{t['task_id']}"] = {str(i): snapshot(eval_settle(env, st[i], 1000 + i)) for i in range(10)}
        env.close()
    for lid in LAYS:
        d = root / "layouts" / lid
        env = control_env(d / f"{lid}.bddl")
        st = load_init_states(d / "init_states.npy")
        res[lid] = {str(i): snapshot(eval_settle(env, st[i], 1000 + i)) for i in range(len(st))}
        env.close()
        print(lid, flush=True)
    ref = res["L00/t8"]
    names = ref["0"].keys()
    res["orig"] = {"mean": {k: np.mean([ref[str(i)][k] for i in range(10)], axis=0).round(4).tolist() for k in names}}
    (root / "targets.json").write_text(json.dumps(res) + "\n")
    print(root / "targets.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
