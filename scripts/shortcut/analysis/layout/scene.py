"""T044 layout scenes on the CPU: layout BDDL, init-state sampling and checks, realized poses (no renderer).

A layout's init states come from LIBERO's own placement sampler on the layout BDDL (env.seed(s); env.reset();
20 no-op settle steps, the variants `resample` path). A candidate state is kept when, loaded the way the eval
loads it (reset → set_init_state → 10 no-op steps):
- every object / fixture is within POS_TOL of its region center (nothing slid or was pushed away),
- no movable object fell (z within FALL_TOL of its resting height in the original scene),
- no two scene objects / fixtures touch (MuJoCo contacts between different objects; table / robot excluded),
- every footprint (geom AABB) lies on the table top,
- no goal of the layout's tasks is true (goals that are true in every candidate are reported, not filtered:
  that layout × task pair is infeasible).
The first N kept states (by seed) are the layout's init states, shared by all 41 tasks.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # scripts/shortcut

from variants.bddl_io import Problem  # noqa: E402
from variants.generate import (  # noqa: E402
    control_env,
    eval_settle,
    flat_state,
    settle,
    suite_tasks,
)
from variants.goals import eval_predicate  # noqa: E402

from layouts import OBJECT, ORIG, SHORT  # noqa: E402

BASE_TASK = 8  # all 10 Goal BDDLs share the scene; any one works as the layout base
POS_TOL = 0.025
FALL_TOL = 0.05
TABLE_HALF = (0.5, 0.6)  # table_full_size (1.0, 1.2) / 2, table centered at the workspace origin
SEED0 = 44_000
REST_Z = {  # resting z (world) of each movable object in the original scene (task 8 init 0–2, after the eval settle)
    "akita_black_bowl_1": 0.898,
    "cream_cheese_1": 0.909,
    "wine_bottle_1": 0.899,
    "plate_1": 0.9025,
}


def layout_problem(lay: dict[str, Any], base_bddl: str | None = None) -> tuple[Problem, list[dict[str, Any]]]:
    p = Problem.read(base_bddl or suite_tasks("libero_goal")[BASE_TASK]["bddl"])
    done = [p.set_region(reg, e.get("xy"), e.get("yaw")) for reg, e in lay["region_edits"].items()]
    return p, done


def _root_names(e: Any) -> dict[int, str]:
    m = e.sim.model
    roots = {}
    for name, bid in e.obj_body_id.items():
        roots[int(m.body_rootid[bid])] = name
    for b in range(m.nbody):  # the robot (arm, gripper, mount) counts as one body: "robot"
        if m.body_id2name(b).startswith(("robot0_", "gripper0_", "mount0_")):
            roots.setdefault(int(m.body_rootid[b]), "robot")
    return roots


def contacts(e: Any) -> list[tuple[str, str]]:
    """Pairs of different scene objects / fixtures in contact (table, robot and world excluded)."""
    m, d = e.sim.model, e.sim.data
    roots = _root_names(e)
    out = set()
    for i in range(d.ncon):
        c = d.contact[i]
        b1 = int(m.body_rootid[m.geom_bodyid[c.geom1]])
        b2 = int(m.body_rootid[m.geom_bodyid[c.geom2]])
        n1, n2 = roots.get(b1), roots.get(b2)
        if n1 and n2 and n1 != n2:
            out.add(tuple(sorted((n1, n2))))
    return sorted(out)


def footprints(e: Any) -> dict[str, list[float]]:
    """{name: [xmin, ymin, xmax, ymax]} in the table frame, from the collision geoms' world AABBs."""
    m, d = e.sim.model, e.sim.data
    roots = _root_names(e)
    off = np.asarray(e.workspace_offset, dtype=np.float64)[:2]
    box: dict[str, list[float]] = {}
    for g in range(m.ngeom):
        n = roots.get(int(m.body_rootid[m.geom_bodyid[g]]))
        if not n or m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
            continue
        R = d.geom_xmat[g].reshape(3, 3)
        aabb = np.asarray(m.geom_aabb[g], dtype=np.float64)  # local center (3) + half extents (3)
        c = (d.geom_xpos[g] + R @ aabb[:3])[:2] - off
        ext = np.abs(R[:2, :3]) @ aabb[3:]
        lo, hi = c - ext, c + ext
        b = box.setdefault(n, [math.inf, math.inf, -math.inf, -math.inf])
        b[0], b[1] = min(b[0], lo[0]), min(b[1], lo[1])
        b[2], b[3] = max(b[2], hi[0]), max(b[3], hi[1])
    return {k: [round(float(v), 4) for v in b] for k, b in box.items()}


def poses(e: Any) -> dict[str, dict[str, Any]]:
    """{name: {xy (table frame), z, yaw_deg}} of every object and fixture."""
    off = np.asarray(e.workspace_offset, dtype=np.float64)
    out = {}
    for name, bid in e.obj_body_id.items():
        p = np.array(e.sim.data.body_xpos[bid], dtype=np.float64)
        R = np.array(e.sim.data.body_xmat[bid]).reshape(3, 3)
        yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
        out[name] = {
            "xy": [round(float(p[0] - off[0]), 4), round(float(p[1] - off[1]), 4)],
            "z": round(float(p[2]), 4),
            "yaw_deg": round(yaw, 1),
        }
    return out


def check_candidate(
    e: Any, lay: dict[str, Any], goals: dict[str, list[list[str]]]
) -> tuple[list[str], list[str]]:
    """(problems, goals true now) of a loaded state."""
    errs: list[str] = []
    ps = poses(e)
    for short, name in OBJECT.items():
        want = np.asarray(lay["pos"][short])
        got = np.asarray(ps[name]["xy"])
        dxy = float(np.linalg.norm(got - want))
        # region center vs body origin: the original scene has offsets up to ~2 cm (cheese, plate, wine)
        tol = POS_TOL + 0.01
        if dxy > tol:
            errs.append(f"{short}: {dxy * 100:.1f} cm from its region center")
        if name in REST_Z and ps[name]["z"] < REST_Z[name] - FALL_TOL:
            errs.append(f"{short}: fell (z {ps[name]['z']:.3f})")
    for a, b in contacts(e):
        errs.append(f"contact {a} – {b}")
    for name, (x0, y0, x1, y1) in footprints(e).items():
        if name == "robot":
            continue
        if x0 < -TABLE_HALF[0] or x1 > TABLE_HALF[0] or y0 < -TABLE_HALF[1] or y1 > TABLE_HALF[1]:
            errs.append(f"{name}: footprint off the table ({x0:.2f}..{x1:.2f}, {y0:.2f}..{y1:.2f})")
    true_now = [g for g, preds in goals.items() if preds and all(eval_predicate(e, p) for p in preds)]
    return errs, true_now


def sample_layout(
    lay: dict[str, Any],
    bddl_path: str | Path,
    goals: dict[str, list[list[str]]],
    exempt: set[str],
    n_keep: int = 10,
    n_scan: int = 40,
    seed0: int = SEED0,
) -> dict[str, Any]:
    """Scan n_scan seeds (at least), keep the first n_keep valid states. Goals true in every candidate
    are `always_true` (infeasible pairs); the other goals must be false in a kept state."""
    env = control_env(bddl_path)
    cands = []
    try:
        k = 0
        while True:
            s = seed0 + k
            try:
                env.seed(s)
                env.reset()
            except Exception as ex:  # RandomizationError: sampler could not place it
                cands.append({"seed": s, "state": None, "errs": [f"sampler: {type(ex).__name__}"], "true": []})
                k += 1
                if k >= n_scan and sum(1 for c in cands if c["state"] is not None) == 0:
                    break
                continue
            settle(env)
            st = flat_state(env.env)
            e = eval_settle(env, st, 1000 + k)
            errs, true_now = check_candidate(e, lay, goals)
            cands.append({"seed": s, "state": st, "errs": errs, "true": true_now, "poses": poses(e)})
            k += 1
            ok_so_far = [c for c in cands if c["state"] is not None and not c["errs"]]
            if k >= n_scan:
                always = _always(cands, goals, exempt)
                good = [c for c in ok_so_far if not (set(c["true"]) - always - exempt)]
                if len(good) >= n_keep or k >= 400:
                    break
    finally:
        env.close()
    always = _always(cands, goals, exempt)
    kept, dropped = [], []
    for c in cands:
        why = list(c["errs"]) + [f"goal {g} true at t=0" for g in sorted(set(c["true"]) - always - exempt)]
        if c["state"] is not None and not why and len(kept) < n_keep:
            kept.append(c)
        elif why:
            dropped.append({"seed": c["seed"], "why": why})
    return {"kept": kept, "dropped": dropped, "always_true": sorted(always), "n_scanned": len(cands)}


def _always(cands: list[dict[str, Any]], goals: dict[str, Any], exempt: set[str]) -> set[str]:
    placed = [c for c in cands if c["state"] is not None and not c["errs"]]
    if not placed:
        return set()
    return {g for g in goals if g not in exempt and all(g in c["true"] for c in placed)}


__all__ = ["SHORT", "ORIG", "layout_problem", "sample_layout", "poses", "contacts", "footprints"]
