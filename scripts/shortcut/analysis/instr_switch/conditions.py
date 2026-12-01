"""T043 conditions: mid-episode instruction switch at grasp (pi05lib, LIBERO-Goal composition candidates).

Task numbers are the user's 1–10 (= LIBERO-Goal t0–t9, ctl_t{N-1}_train). X→Y = sentence X until the target object
is held (bench/ours/schedule.py), then Y. Composition conditions run in the candidate's own variant scene (cand31
specs), ② destination swaps in the training scene of the first task X.
"""

from __future__ import annotations

from typing import Any

TRAIN = {
    1: "open the middle drawer of the cabinet",
    2: "put the bowl on the stove",
    3: "put the wine bottle on top of the cabinet",
    4: "open the top drawer and put the bowl inside",
    5: "put the bowl on top of the cabinet",
    6: "push the plate to the front of the stove",
    7: "put the cream cheese in the bowl",
    8: "turn on the stove",
    9: "put the bowl on the plate",
    10: "put the wine bottle on the rack",
}
BOWL, WINE, CHEESE = "akita_black_bowl_1", "wine_bottle_1", "cream_cheese_1"
OBJ_SHORT = {BOWL: "bowl", WINE: "wine", CHEESE: "cheese"}

# cand: (C sentence, target object, A tasks (object source), B tasks (destination source), original new /10)
CANDS: dict[str, tuple[str, str, list[int], list[int], int]] = {
    "g08": ("put the wine bottle on the stove", WINE, [3, 10], [2], 5),
    "g09": ("put the bowl on the rack", BOWL, [2, 5, 9], [10], 0),
    "g10": ("put the cream cheese on the stove", CHEESE, [7], [2], 9),
    "g14": ("put the wine bottle in the bowl", WINE, [3, 10], [7], 0),
    "g15": ("put the wine bottle on the plate", WINE, [3, 10], [9], 3),
    "g16": ("put the cream cheese on top of the cabinet", CHEESE, [7], [3, 5], 10),
    "g26": ("put the cream cheese on the plate", CHEESE, [7], [9], 5),
    "g27": ("put the cream cheese on the rack", CHEESE, [7], [10], 0),
}
# ② destination swaps inside training tasks: (X, Y), object of X
DST_PAIRS = [(2, 5), (2, 9), (5, 2), (5, 9), (9, 2), (9, 5), (3, 10), (10, 3)]
DST_OBJ = {2: BOWL, 5: BOWL, 9: BOWL, 3: WINE, 10: WINE}

# training task → (object, destination) for the pick-and-place tasks (goal predicate names, t-index = N-1)
DEST = {2: "stove", 3: "cabinet top", 5: "cabinet top", 7: "bowl", 9: "plate", 10: "rack"}
C_DEST = {"g08": "stove", "g09": "rack", "g10": "stove", "g14": "bowl", "g15": "plate", "g16": "cabinet top",
          "g26": "plate", "g27": "rack"}  # fmt: skip
B_OBJ = {2: BOWL, 3: WINE, 5: BOWL, 7: CHEESE, 9: BOWL, 10: WINE}  # the object named in training task B


def comp_conditions() -> list[dict[str, Any]]:
    """Composition conditions, one dict per (candidate, group, first, then)."""
    out = []
    for g, (c_text, obj, a_list, b_list, orig) in CANDS.items():
        base = {"cand": g, "object": obj, "variant": g, "orig_new": orig, "C": c_text}
        for a in a_list:
            for b in b_list:
                out.append({**base, "group": "AB", "name": f"{g}-a{a}-b{b}", "A": a, "B": b,
                            "first": TRAIN[a], "then": TRAIN[b]})  # fmt: skip
        for a in a_list:
            out.append({**base, "group": "AC", "name": f"{g}-a{a}-c", "A": a, "B": None,
                        "first": TRAIN[a], "then": c_text})  # fmt: skip
        for b in b_list:
            out.append({**base, "group": "CB", "name": f"{g}-c-b{b}", "A": None, "B": b,
                        "first": c_text, "then": TRAIN[b]})  # fmt: skip
        out.append(
            {**base, "group": "CC", "name": f"{g}-c-c", "A": None, "B": None, "first": c_text, "then": None}
        )
    return out


def dst_conditions() -> list[dict[str, Any]]:
    return [
        {
            "group": "DST",
            "name": f"dst-t{x}-t{y}",
            "X": x,
            "Y": y,
            "object": DST_OBJ[x],
            "variant": f"ctl_t{x - 1:02d}_train",
            "first": TRAIN[x],
            "then": TRAIN[y],
        }  # fmt: skip
        for x, y in DST_PAIRS
    ]


def job(c: dict[str, Any], variants_dir: str | None) -> dict[str, Any]:
    j: dict[str, Any] = {"benchmark": "ours", "suite": "libero_goal", "condition": "custom", "name": c["name"],
                         "episodes": 10, "variants": [c["variant"]]}  # fmt: skip
    if variants_dir:
        j["variants_dir"] = variants_dir
    if c["then"] is not None:
        j["instruction_schedule"] = {
            "first": c["first"],
            "then": c["then"],
            "on": "grasp",
            "object": c["object"],
        }
    return j
