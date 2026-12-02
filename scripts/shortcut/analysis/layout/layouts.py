"""T044 LIBERO-Goal scene layouts: 16 layouts (original, 9 LIBERO-PRO position swaps, 6 new) as BDDL region edits.

All 10 LIBERO-Goal tasks share one scene (same regions and :init), so a layout = new centers (and yaw) for the
table regions that place the objects and fixtures. Coordinates are the BDDL region frame (table frame, m):
-x = robot side (top of the policy-view image), +y = image left.

Region edits are what `scene.regions` in a variant YAML takes ({region: {xy, yaw}}). A layout also moves the goal
region `stove_front_region` with the stove (same table-frame offset), since "the front of the stove" is a place
defined by the stove.
"""

from __future__ import annotations

import math
from typing import Any

PI = math.pi
SHORT = {  # short name used in tables → full region name
    "plate": "main_table_plate_region",
    "bowl": "main_table_akita_black_bowl_region",
    "wine bottle": "main_table_wine_bottle_region",
    "cream cheese": "main_table_cream_cheese_region",
    "stove": "main_table_stove_region",
    "cabinet": "main_table_cabinet_region",
    "wine rack": "main_table_wine_rack_region",
}
FRONT = "main_table_stove_front_region"
OBJECT = {  # short name → scene object / fixture
    "plate": "plate_1",
    "bowl": "akita_black_bowl_1",
    "wine bottle": "wine_bottle_1",
    "cream cheese": "cream_cheese_1",
    "stove": "flat_stove_1",
    "cabinet": "wooden_cabinet_1",
    "wine rack": "wine_rack_1",
}
FIXTURES = ("stove", "cabinet", "wine rack")
# original region centers (BDDL ranges are 2 cm squares; stove_front 8 cm) and yaw
ORIG: dict[str, tuple[float, float]] = {
    "plate": (0.05, -0.02),
    "bowl": (-0.09, 0.0),
    "wine bottle": (-0.20, -0.05),
    "cream cheese": (-0.05, 0.13),
    "stove": (-0.41, 0.21),
    "cabinet": (0.03, -0.24),
    "wine rack": (-0.26, -0.26),
}
ORIG_YAW = {"stove": 0.0, "cabinet": PI, "wine rack": PI}
ORIG_FRONT = (-0.05, 0.21)
FRONT_OFFSET = (ORIG_FRONT[0] - ORIG["stove"][0], ORIG_FRONT[1] - ORIG["stove"][1])  # (+0.36, 0)
CHEESE_FRONT = (ORIG["cream cheese"][0] + 0.10, ORIG["cream cheese"][1])  # "in front of the cream cheese"

# LIBERO-PRO libero_ood/ood_spatial_relation.yaml (libero_goal): 38 (task, object, swap partner) entries.
# Every Goal task shares one scene, so they reduce to 9 distinct pairwise swaps (README: the full mapping).
PRO_SWAPS = {
    "P01": ("bowl", "wine bottle"),
    "P02": ("bowl", "plate"),
    "P03": ("bowl", "cream cheese"),
    "P04": ("cabinet", "stove"),
    "P05": ("cabinet", "wine rack"),
    "P06": ("wine bottle", "plate"),
    "P07": ("wine bottle", "cream cheese"),
    "P08": ("plate", "cream cheese"),
    "P09": ("stove", "cream cheese"),
}
PRO_NAME = {  # scene name in the PRO YAML → short name
    "akita_black_bowl_1": "bowl",
    "wine_bottle_1": "wine bottle",
    "plate_1": "plate",
    "cream_cheese_1": "cream cheese",
    "flat_stove_1": "stove",
    "wooden_cabinet_1": "cabinet",
    "wine_rack_1": "wine rack",
}


def _layout(
    lid: str, title: str, pos: dict[str, tuple[float, float]], yaw: dict[str, float], notes: list[str]
) -> dict[str, Any]:
    """Full layout: every object's region center, fixture yaw, stove_front center, and the region edits."""
    full_pos = {k: pos.get(k, ORIG[k]) for k in ORIG}
    full_yaw = {k: yaw.get(k, ORIG_YAW[k]) for k in ORIG_YAW}
    sx, sy = full_pos["stove"]
    front = (round(sx + FRONT_OFFSET[0], 4), round(sy + FRONT_OFFSET[1], 4))
    edits: dict[str, dict[str, Any]] = {}
    for k in ORIG:
        e: dict[str, Any] = {}
        if full_pos[k] != ORIG[k]:
            e["xy"] = [round(full_pos[k][0], 4), round(full_pos[k][1], 4)]
        if k in ORIG_YAW and abs(full_yaw[k] - ORIG_YAW[k]) > 1e-9:
            e["yaw"] = round(full_yaw[k], 6)
        if e:
            edits[SHORT[k]] = e
    if front != ORIG_FRONT:
        edits[FRONT] = {"xy": list(front)}
    moved = sorted(k for k in ORIG if full_pos[k] != ORIG[k] or full_yaw.get(k, 0) != ORIG_YAW.get(k, 0))
    return {
        "id": lid,
        "title": title,
        "pos": full_pos,
        "yaw": full_yaw,
        "front": front,
        "front_moved": front != ORIG_FRONT,
        "moved": moved,
        "region_edits": edits,
        "notes": notes,
    }


def _swap(lid: str, a: str, b: str, extra: dict[str, tuple[float, float]] | None = None) -> dict[str, Any]:
    """Pure position swap: the two region centers are exchanged; each object keeps its own yaw.

    (LIBERO-PRO's own files exchange the :init region names, so a fixture also takes the other region's yaw;
    in the Goal scene that only matters for P04, where it would turn the cabinet and the stove by 180°.
    We keep each fixture's orientation, so the drawers and the stove knob face as in training.)"""
    pos = {a: ORIG[b], b: ORIG[a]}
    notes = [f"{a} ↔ {b} (region centers exchanged, orientation kept)"]
    if extra:
        for k, d in extra.items():
            pos[k] = (pos[k][0] + d[0], pos[k][1] + d[1])
            notes.append(f"{k} shifted by ({d[0] * 100:+.0f}, {d[1] * 100:+.0f}) cm after the swap")
    return _layout(lid, f"{a} ↔ {b}", pos, {}, notes)


def layouts(p09_stove_shift: tuple[float, float] = (0.0, -0.05), adjust: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """All 16 layouts in run order. `adjust` = {layout id: {short name: (dx, dy)}} overlap fixes."""
    adjust = adjust or {}
    out: dict[str, dict[str, Any]] = {"L00": _layout("L00", "original", {}, {}, ["original LIBERO-Goal layout"])}
    for lid, (a, b) in PRO_SWAPS.items():
        extra = {"stove": p09_stove_shift} if lid == "P09" else None
        out[lid] = _swap(lid, a, b, extra)
    # P04: at the stove's spot (image left) the cabinet with its own yaw shows its back to the scene and its
    # drawers face the table edge. Turn it 180° so the drawers face the scene centre (as LIBERO-PRO's own file
    # does: the cabinet takes stove_region's yaw 0; PRO would also turn the stove 180°, we keep the stove's yaw).
    p04 = out["P04"]
    out["P04"] = _layout(
        "P04", p04["title"], {k: v for k, v in p04["pos"].items() if v != ORIG[k]}, {"cabinet": ORIG_YAW["cabinet"] - PI},
        p04["notes"] + ["cabinet turned 180° so its drawers face the scene centre (LIBERO-PRO's file does the same)"],
    )
    new = {
        "N1": ("wine bottle → in front of the cream cheese", {"wine bottle": CHEESE_FRONT}, {}),
        "N2": ("bowl → in front of the cream cheese", {"bowl": CHEESE_FRONT}, {}),
        "N3": ("plate → in front of the cream cheese", {"plate": CHEESE_FRONT}, {}),
        "N4": ("stove → in front of the cream cheese", {"stove": CHEESE_FRONT}, {}),
        "N5": (
            "cabinet ↔ cream cheese, cabinet +5 cm to the camera, turned 180°",
            {"cabinet": (ORIG["cream cheese"][0] + 0.05, ORIG["cream cheese"][1]), "cream cheese": ORIG["cabinet"]},
            {"cabinet": ORIG_YAW["cabinet"] - PI},
        ),
        "N6": (
            "wine rack ↔ cream cheese, rack +5 cm to the camera, turned 180°",
            {"wine rack": (ORIG["cream cheese"][0] + 0.05, ORIG["cream cheese"][1]), "cream cheese": ORIG["wine rack"]},
            {"wine rack": ORIG_YAW["wine rack"] - PI},
        ),
    }
    for lid, (title, pos, yaw) in new.items():
        out[lid] = _layout(lid, title, pos, yaw, [title])
    for lid, shifts in adjust.items():
        lay = out[lid]
        pos = dict(lay["pos"])
        notes = list(lay["notes"])
        for k, d in shifts.items():
            pos[k] = (pos[k][0] + d[0], pos[k][1] + d[1])
            notes.append(f"{k} shifted by ({d[0] * 100:+.0f}, {d[1] * 100:+.0f}) cm to clear an overlap")
        out[lid] = _layout(lid, lay["title"], {k: v for k, v in pos.items() if v != ORIG[k]}, {
            k: v for k, v in lay["yaw"].items() if v != ORIG_YAW[k]
        }, notes)
    return out
