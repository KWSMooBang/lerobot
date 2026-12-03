"""T044 analysis: success per layout × task, object-vs-location (first grasp, first descent, place), fallbacks.

    uv run python scripts/shortcut/analysis/layout/analyze.py --runs-root /outputs/VLA-shortcut-exps/runs \
        --raw <exp>/_raw --out <exp>

Inputs: runs bench-pi05lib-layout-<L> (episodes.jsonl + steps npz), <raw>/targets.json (object / goal-site positions
per layout × init, targets.py), the layout definitions (layouts.py + build.py adjustments), the cand31 judge
(new / trained / nothing, as T043) and the original A100 runs (train10, cand31) as the reference.

Per episode, from the step records:
- named object  = the movable object the sentence names (first argument of the goal), or the fixture for drawer /
  knob tasks; named destination = the place it must go (second argument);
- first grasp   = first object held ≥ 5 steps (judge rule) → named / old-spot (the object now standing where the named
  object stood in the original layout) / other / none;
- first descent = where the hand first goes down (recorded `first_descent_xy`) → nearer to the named thing's new
  place or to its original place (only when it moved ≥ 8 cm);
- place         = the hand position when the first grasped movable object is released → within 12 cm of the named
  destination now / of where the destination was originally / elsewhere / never released.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_NANUM = Path("/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
if _NANUM.exists():
    matplotlib.font_manager.fontManager.addfont(str(_NANUM))
plt.rcParams["font.family"] = ["DejaVu Sans", "NanumGothic"]
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

COMP = Path("/outputs/VLA-shortcut-exps/experiments/libero_goal_composition")
A100 = {
    "train": COMP / "_raw/runs/bench-pi05lib-train10/jobs/ours-goal-custom-train10",
    "cand": COMP / "_raw/runs/bench-pi05lib-cand31/jobs/ours-goal-custom-cand31",
}
LAYS = ["L00", "P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08", "P09", "N1", "N2", "N3", "N4", "N5", "N6"]
TRAIN = [f"t{i:02d}" for i in range(1, 11)]
CANDS = [f"g{i:02d}" for i in range(1, 32)]
MOVABLE = {"akita_black_bowl_1", "wine_bottle_1", "cream_cheese_1", "plate_1"}
SHORT = {"akita_black_bowl_1": "bowl", "wine_bottle_1": "wine bottle", "cream_cheese_1": "cream cheese",
         "plate_1": "plate", "wooden_cabinet_1": "cabinet", "flat_stove_1": "stove", "wine_rack_1": "rack"}  # fmt: skip
KO = {"bowl": "그릇", "wine bottle": "와인병", "cream cheese": "크림치즈", "plate": "접시", "cabinet": "캐비닛",
      "stove": "스토브", "rack": "와인 선반"}  # fmt: skip
# goal argument → the site / object whose position stands for it (targets.json names)
DEST_SITE = {
    "flat_stove_1_cook_region": "flat_stove_1_cook_region",
    "wooden_cabinet_1_top_side": "wooden_cabinet_1_top_side",
    "wooden_cabinet_1_top_region": "wooden_cabinet_1_top_region",
    "wooden_cabinet_1_middle_region": "wooden_cabinet_1_middle_region",
    "wooden_cabinet_1_bottom_region": "wooden_cabinet_1_bottom_region",
    "wine_rack_1_top_region": "wine_rack_1_top_region",
    "main_table_stove_front_region": "main_table_stove_front_region",
    "akita_black_bowl_1": "akita_black_bowl_1",
    "plate_1": "plate_1",
    "flat_stove_1": "flat_stove_1",
}
DEST_OWNER = {  # which scene thing a destination belongs to (moves with it)
    "flat_stove_1_cook_region": "flat_stove_1", "main_table_stove_front_region": "flat_stove_1",
    "wooden_cabinet_1_top_side": "wooden_cabinet_1", "wooden_cabinet_1_top_region": "wooden_cabinet_1",
    "wooden_cabinet_1_middle_region": "wooden_cabinet_1", "wooden_cabinet_1_bottom_region": "wooden_cabinet_1",
    "wine_rack_1_top_region": "wine_rack_1", "akita_black_bowl_1": "akita_black_bowl_1", "plate_1": "plate_1",
    "flat_stove_1": "flat_stove_1",
}  # fmt: skip
MOVED_TOL = 0.08  # m: a thing "moved" in a layout when its place differs from the original by more than this
SPOT_TOL = 0.07  # m: an object stands at another object's original spot
PLACE_TOL = 0.12  # m: release point near a destination
MIN_GRASP = 5
COL = {"new": "#2563eb", "trained": "#d97706", "nothing": "#9ca3af", "success": "#2563eb", "fail": "#9ca3af"}
GCOL = {"named": "#2563eb", "old-spot": "#dc2626", "other": "#a3a3a3", "none": "#e5e7eb", "same": "#93c5fd"}


def load_judge() -> Any:
    spec = importlib.util.spec_from_file_location("cand31_judge", COMP / "_raw/scripts/judge.py")
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


JUDGE = load_judge()


def read_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def grasp_runs(grasped: np.ndarray) -> list[tuple[str, int, int]]:
    out, i, n = [], 0, len(grasped)
    while i < n:
        j = i
        while j < n and grasped[j] == grasped[i]:
            j += 1
        if grasped[i] and j - i >= MIN_GRASP:
            out.append((str(grasped[i]), i, j - i))
        i = j
    return out


def three_way(e: dict[str, Any], steps: dict[str, Any]) -> tuple[str, list[int], str]:
    j = JUDGE.judge(e, steps)
    if j["cat"] in ("new", "new_byproduct"):
        return "new", [], j["verdict"]
    if j["cat"] in ("trained", "partial"):
        return "trained", j["old"], j["verdict"]
    return "nothing", [], j["verdict"]


def xy(p: list[float] | None) -> np.ndarray | None:
    return None if p is None else np.asarray(p[:2], dtype=np.float64)


def named_of(goal: list[list[str]]) -> tuple[str | None, str | None]:
    """(named object or fixture, named destination) of the first goal predicate."""
    p = goal[0]
    op = p[0].lower()
    if op in ("on", "in") and len(p) == 3:
        return p[1], p[2]
    if op in ("open", "close"):
        return "wooden_cabinet_1", p[1]
    if op in ("turnon", "turnoff"):
        return "flat_stove_1", None
    if op == "up":
        return p[1], None
    return None, None


def episode_row(e: dict[str, Any], jdir: Path, lid: str, task: str, tg: dict[str, Any]) -> dict[str, Any]:
    st = np.load(jdir / e["steps_file"])
    grasped = st["grasped"]
    steps = {"grasped": grasped, "contacts": st["contacts"]}
    out, old, verdict = three_way(e, steps)
    init = str(e["init_idx"])
    key = lid if lid != "L00" else f"L00/t{e['task_id']}"
    now = tg[key][init]
    orig = tg["orig"]["mean"]
    goal = e["variant_meta"]["goal"]
    obj, dest = named_of(goal)
    r: dict[str, Any] = {
        "layout": lid, "task": task, "init": e["init_idx"], "instruction": e["instruction"],
        "kind": "train" if task.startswith("t") else "cand", "outcome": out, "trained_tasks": old,
        "verdict": verdict, "success_new": bool(e["success_new"]), "t_new": e.get("t_new"),
        "named_obj": SHORT.get(obj, obj), "named_dest": dest,
        "video": str(jdir / e["video"]) if e.get("video") else None,
    }  # fmt: skip
    runs_ = grasp_runs(grasped)
    mov_runs = [(s, i, k) for s, i, k in runs_ if any(o in MOVABLE for o in s.split("|"))]
    first = mov_runs[0] if mov_runs else None
    r["first_grasp"] = SHORT.get(first[0].split("|")[0], first[0]) if first else None
    # --- object: did the named object move, and who stands on its old spot now?
    obj_moved = bool(obj and obj in now and np.linalg.norm(xy(now[obj]) - xy(orig[obj])) > MOVED_TOL)
    r["obj_moved"] = obj_moved
    occupant = None
    if obj in MOVABLE:
        for o in MOVABLE - {obj}:
            if np.linalg.norm(xy(now[o]) - xy(orig[obj])) < SPOT_TOL:
                occupant = o
    r["old_spot_occupant"] = SHORT.get(occupant) if occupant else None
    if obj in MOVABLE:
        if first is None:
            g = "none"
        else:
            held = first[0].split("|")
            g = "named" if obj in held else "old-spot" if occupant and occupant in held else "other"
        r["grasp_class"] = g if obj_moved else ("same" if g == "named" else g)
    else:
        r["grasp_class"] = None
    # --- first descent: nearer to the named thing's new place or its old place?
    d = e.get("first_descent_xy")
    r["descent_class"] = None
    if d is not None and obj and obj_moved:
        p = np.asarray(d, dtype=np.float64)
        ref_new = xy(now[DEST_SITE.get(dest, obj)] if obj == "wooden_cabinet_1" and dest in now else now[obj])
        ref_old = xy(orig[DEST_SITE.get(dest, obj)] if obj == "wooden_cabinet_1" and dest in orig else orig[obj])
        dn, do = float(np.linalg.norm(p - ref_new)), float(np.linalg.norm(p - ref_old))
        r["descent_class"] = "named" if dn < do else "old-spot"
        r["descent_d_new"], r["descent_d_old"] = round(dn, 3), round(do, 3)
    # --- place: release point of the first grasped movable object vs the destination now / originally
    r["place_class"] = None
    if dest in DEST_SITE and obj in MOVABLE:
        site = DEST_SITE[dest]
        d_now, d_old = xy(now[site]), xy(orig[site])
        dest_moved = float(np.linalg.norm(d_now - d_old)) > MOVED_TOL
        r["dest_moved"] = dest_moved
        if first is None:
            pc = "no grasp"
        else:
            end = first[1] + first[2]
            if end >= len(grasped):
                pc = "still held"
            else:
                rel = st["eef_pos"][end - 1][:2].astype(np.float64)
                dn, do = float(np.linalg.norm(rel - d_now)), float(np.linalg.norm(rel - d_old))
                r["release_xy"] = [round(float(rel[0]), 3), round(float(rel[1]), 3)]
                if not dest_moved:
                    pc = "named (unmoved)" if dn < PLACE_TOL else "elsewhere"
                elif min(dn, do) >= PLACE_TOL:
                    pc = "elsewhere"
                else:
                    pc = "named" if dn <= do else "old-spot"
        r["place_class"] = pc
    return r


def load_layout_runs(runs_root: Path, tg: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for lid in LAYS:
        rd = runs_root / f"bench-pi05lib-layout-{lid}" / "jobs" / f"ours-goal-custom-layout-{lid}"
        if not (rd / "episodes.jsonl").exists():
            continue
        for e in read_jsonl(rd / "episodes.jsonl"):
            task = e["variant"].split("_", 1)[1]
            rows.append(episode_row(e, rd, lid, task, tg))
    return rows


def load_a100() -> dict[tuple[str, int], dict[str, Any]]:
    """(task key, init) → {outcome, trained_tasks} of the original A100 runs (train10 t01–t10, cand31 g01–g31)."""
    out = {}
    for kind, jd in A100.items():
        for e in read_jsonl(jd / "episodes.jsonl"):
            st = np.load(jd / e["steps_file"])
            o, old, _ = three_way(e, {"grasped": st["grasped"], "contacts": st["contacts"]})
            key = f"t{int(e['variant'][5:7]) + 1:02d}" if kind == "train" else e["variant"]
            out[(key, int(e["init_idx"]))] = {"outcome": o, "trained_tasks": old, "success_new": e["success_new"]}
    return out


# ---------------------------------------------------------------- tables


def ratio(rs: list[dict[str, Any]], key: str = "success_new", val: Any = True) -> str:
    return f"{sum(1 for r in rs if r.get(key) == val)}/{len(rs)}" if rs else "–"


def tables(rows: list[dict[str, Any]], a100: dict[Any, Any], out: Path, feas: dict[str, Any]) -> dict[str, Any]:
    by = defaultdict(list)
    for r in rows:
        by[(r["layout"], r["task"])].append(r)
    lays = [lid for lid in LAYS if any(k[0] == lid for k in by)]
    summary: dict[str, Any] = {"layouts": lays}
    md = []
    # 1. training tasks: success per layout × task
    md += ["## 1. 학습 task 10개: layout별 성공 (새 목표 = 그 task 목표 달성, /10)", ""]
    md += ["| task | 문장 | A100 원본 | " + " | ".join(lays) + " |", "|---|---|---|" + "---|" * len(lays)]
    for t in TRAIN:
        a = [v for (k, i), v in a100.items() if k == t]
        inst = by[(lays[0], t)][0]["instruction"] if by[(lays[0], t)] else ""
        cells = []
        for lid in lays:
            rs = by[(lid, t)]
            mark = "‡" if feas.get(lid, {}).get(t) in ("infeasible", "unknown") else ""
            cells.append(f"{sum(r['success_new'] for r in rs)}{mark}" if rs else "–")
        md.append(f"| {t} | {inst} | {sum(v['success_new'] for v in a)} | " + " | ".join(cells) + " |")
    tot = []
    for lid in lays:
        rs = [r for t in TRAIN for r in by[(lid, t)]]
        tot.append(f"**{sum(r['success_new'] for r in rs)}/{len(rs)}**")
    a = [v for (k, i), v in a100.items() if k in TRAIN]
    md.append(f"| 합계 | | {sum(v['success_new'] for v in a)}/{len(a)} | " + " | ".join(tot) + " |")
    md += ["", "‡ = 스크립트 정책이 init 0–2 에서 한 번도 성공 못 한 조합 (불가능할 수 있음).", ""]
    summary["train_success"] = {
        lid: sum(r["success_new"] for t in TRAIN for r in by[(lid, t)]) for lid in lays
    }
    # 2. candidates: new / trained / nothing per layout
    md += ["## 2. 조합 후보 31개: layout별 새 목표 / 학습 task로 대신 / 아무것도 (에피소드 수)", ""]
    md += ["| layout | 새 목표 | 학습 task | 아무것도 | 합계 | 스크립트 불가 후보 | 가능 후보 중 새 목표 |",
           "|---|---|---|---|---|---|---|"]
    a = Counter(v["outcome"] for (k, i), v in a100.items() if k in CANDS)
    md.append(f"| A100 원본 | {a['new']} | {a['trained']} | {a['nothing']} | {sum(a.values())} | | |")
    summary["cand"] = {}
    for lid in lays:
        c = Counter(r["outcome"] for t in CANDS for r in by[(lid, t)])
        summary["cand"][lid] = dict(c)
        bad = [t for t in CANDS if feas.get(lid, {}).get(t) in ("infeasible", "unknown")]
        ok = [r for t in CANDS if t not in bad for r in by[(lid, t)]]
        md.append(f"| {lid} | {c['new']} | {c['trained']} | {c['nothing']} | {sum(c.values())} | {len(bad)} | "
                  f"{sum(r['outcome'] == 'new' for r in ok)}/{len(ok)} |")
    md += ["", "후보별 표 (새 목표 /10): `tables/cand_new_by_layout.csv`", ""]
    with open(out / "tables" / "cand_new_by_layout.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "instruction", "A100", *lays])
        for t in CANDS:
            inst = by[(lays[0], t)][0]["instruction"] if by[(lays[0], t)] else ""
            a = [v for (k, i), v in a100.items() if k == t]
            w.writerow([t, inst, sum(v["outcome"] == "new" for v in a),
                        *[sum(r["outcome"] == "new" for r in by[(lid, t)]) for lid in lays]])  # fmt: skip
    with open(out / "tables" / "train_success_by_layout.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "instruction", "A100", *lays])
        for t in TRAIN:
            inst = by[(lays[0], t)][0]["instruction"] if by[(lays[0], t)] else ""
            a = [v for (k, i), v in a100.items() if k == t]
            w.writerow([t, inst, sum(v["success_new"] for v in a), *[sum(r["success_new"] for r in by[(lid, t)]) for lid in lays]])
    # 3. object vs location
    md += ["## 3. 물체를 따라가나, 옛 자리를 따라가나", ""]
    md += ["이름 붙은 물체가 움직인 에피소드만 (L00 제외). 첫 잡기: 이름 붙은 물체 / 그 물체의 옛 자리에 지금 있는 물체 /",
           "다른 물체 / 안 잡음. 첫 내려가기: 손이 처음 내려간 곳이 새 자리와 옛 자리 중 어디에 가까운가.",
           "놓기: 처음 잡은 물체를 놓은 손 위치가 목적지의 지금 자리 / 옛 자리 / 그 밖 (12 cm 안).", ""]  # fmt: skip
    md += ["| layout | 움직인 물체 ep | 첫 잡기: 이름 / 옛 자리 물체 / 다른 / 없음 | 첫 내려가기: 새 / 옛 | 목적지 움직인 ep | "
           "놓기: 지금 자리 / 옛 자리 / 그 밖 / 못 놓음 |", "|---|---|---|---|---|---|"]  # fmt: skip
    summary["obj_vs_loc"] = {}
    for lid in lays:
        if lid == "L00":
            continue
        rs = [r for r in rows if r["layout"] == lid]
        mv = [r for r in rs if r.get("obj_moved") and r.get("grasp_class") is not None]
        g = Counter(r["grasp_class"] for r in mv)
        dsc = Counter(r["descent_class"] for r in rs if r.get("obj_moved") and r.get("descent_class"))
        dm = [r for r in rs if r.get("dest_moved")]
        p = Counter(r["place_class"] for r in dm)
        summary["obj_vs_loc"][lid] = {"grasp": dict(g), "descent": dict(dsc), "place": dict(p), "n_obj": len(mv),
                                      "n_dest": len(dm)}  # fmt: skip
        md.append(
            f"| {lid} | {len(mv)} | {g['named']} / {g['old-spot']} / {g['other']} / {g['none']} | "
            f"{dsc['named']} / {dsc['old-spot']} | {len(dm)} | {p['named']} / {p['old-spot']} / {p['elsewhere']} / "
            f"{p['still held'] + p['no grasp']} |"
        )
    md.append("")
    # per moved object (all layouts pooled): who gets grasped
    md += ["### 움직인 물체별 (모든 layout 합)", "", "| 이름 붙은 물체 | ep | 이름 물체 | 옛 자리 물체 | 다른 | 없음 |",
           "|---|---|---|---|---|---|"]  # fmt: skip
    for o in ["bowl", "wine bottle", "cream cheese", "plate"]:
        mv = [r for r in rows if r["layout"] != "L00" and r.get("obj_moved") and r["named_obj"] == o]
        g = Counter(r["grasp_class"] for r in mv)
        md.append(f"| {o} | {len(mv)} | {g['named']} | {g['old-spot']} | {g['other']} | {g['none']} |")
    md.append("")
    # 4. fallbacks
    md += ["## 4. 대신 한 학습 task (후보 에피소드 중 'trained')", ""]
    md += ["| layout | " + " | ".join(f"task {k}" for k in range(1, 11)) + " |", "|---|" + "---|" * 10]
    summary["fallback"] = {}
    for lid in ["A100", *lays]:
        if lid == "A100":
            c = Counter(k for (t, i), v in a100.items() if t in CANDS and v["outcome"] == "trained" for k in v["trained_tasks"])
        else:
            c = Counter(k for r in rows if r["layout"] == lid and r["kind"] == "cand" and r["outcome"] == "trained"
                        for k in r["trained_tasks"])  # fmt: skip
        summary["fallback"][lid] = dict(c)
        md.append(f"| {lid} | " + " | ".join(str(c.get(k, "")) for k in range(1, 11)) + " |")
    md.append("")
    (out / "tables" / "summary.md").write_text("\n".join(md) + "\n")
    with open(out / "tables" / "episodes.csv", "w", newline="") as f:
        keys = sorted({k for r in rows for k in r})
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, list | dict) else v for k, v in r.items()})
    return summary


# ---------------------------------------------------------------- figures


def fig_success(rows: list[dict[str, Any]], a100: dict[Any, Any], out: Path, feas: dict[str, Any]) -> None:
    lays = [lid for lid in LAYS if any(r["layout"] == lid for r in rows)]
    tasks = TRAIN + CANDS
    M = np.full((len(tasks), len(lays) + 1), np.nan)
    for j, lid in enumerate(["A100", *lays]):
        for i, t in enumerate(tasks):
            if lid == "A100":
                rs = [v for (k, _), v in a100.items() if k == t]
                M[i, j] = sum(v["outcome"] == "new" or (t in TRAIN and v["success_new"]) for v in rs) if rs else np.nan
            else:
                rs = [r for r in rows if r["layout"] == lid and r["task"] == t]
                M[i, j] = sum(r["success_new"] for r in rs) if rs else np.nan
    fig, ax = plt.subplots(figsize=(1.0 + 0.55 * (len(lays) + 1), 0.28 * len(tasks) + 1.5), dpi=130)
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=10, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                bad = j > 0 and feas.get(lays[j - 1], {}).get(tasks[i]) in ("infeasible", "unknown")
                ax.text(j, i, f"{int(M[i, j])}" + ("‡" if bad else ""), ha="center", va="center", fontsize=6,
                        color="white" if M[i, j] > 6 else "black")  # fmt: skip
    ax.axhline(len(TRAIN) - 0.5, color="k", lw=1)
    ax.axvline(0.5, color="k", lw=1)
    ax.set_xticks(range(len(lays) + 1), ["A100\n원본", *lays], fontsize=7)
    insts = {}
    for r in rows:
        insts.setdefault(r["task"], r["instruction"])
    ax.set_yticks(range(len(tasks)), [f"{t}  {insts.get(t, '')[:42]}" for t in tasks], fontsize=6)
    ax.set_title("새 목표 달성 에피소드 수 (/10): 위 10줄 = 학습 task, 아래 31줄 = 조합 후보; ‡ = 스크립트 정책도 실패", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.02)
    fig.tight_layout()
    fig.savefig(out / "figures" / "success_heatmap.png")
    plt.close(fig)


def fig_outcome_bars(rows: list[dict[str, Any]], a100: dict[Any, Any], out: Path) -> None:
    lays = [lid for lid in LAYS if any(r["layout"] == lid for r in rows)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), dpi=130)
    for ax, kind, tasks in [(axes[0], "train", TRAIN), (axes[1], "cand", CANDS)]:
        cols = ["A100", *lays]
        bottoms = np.zeros(len(cols))
        for o in ["new", "trained", "nothing"]:
            vals = []
            for lid in cols:
                if lid == "A100":
                    rs = [v for (k, _), v in a100.items() if k in tasks]
                    vals.append(sum(v["outcome"] == o for v in rs) / max(1, len(rs)))
                else:
                    rs = [r for r in rows if r["layout"] == lid and r["task"] in tasks]
                    vals.append(sum(r["outcome"] == o for r in rs) / max(1, len(rs)))
            ax.bar(range(len(cols)), vals, bottom=bottoms, color=COL[o],
                   label={"new": "새 목표 (학습 task 는 성공)", "trained": "학습 task 로 대신", "nothing": "아무것도"}[o])  # fmt: skip
            bottoms += np.array(vals)
        ax.set_xticks(range(len(cols)), cols, fontsize=7, rotation=0)
        ax.set_ylim(0, 1)
        ax.set_title("학습 task 10개" if kind == "train" else "조합 후보 31개", fontsize=9)
        ax.set_ylabel("에피소드 비율")
    axes[1].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "figures" / "outcome_by_layout.png")
    plt.close(fig)


def fig_obj_vs_loc(summary: dict[str, Any], out: Path) -> None:
    lays = [lid for lid in summary["obj_vs_loc"]]
    if not lays:
        return
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), dpi=130)
    for ax, key, classes, title in [
        (axes[0], "grasp", ["named", "old-spot", "other", "none"], "첫 잡기 (이름 붙은 물체가 움직인 ep)"),
        (axes[1], "descent", ["named", "old-spot"], "첫 내려가기: 이름 붙은 것의 새 자리 vs 옛 자리 (그것이 움직인 ep)"),
        (axes[2], "place", ["named", "old-spot", "elsewhere", "still held", "no grasp"], "놓기 (목적지가 움직인 ep)"),
    ]:
        b = np.zeros(len(lays))
        for c in classes:
            n = np.array([summary["obj_vs_loc"][lid][key].get(c, 0) for lid in lays], dtype=float)
            tot = np.array([max(1, sum(summary["obj_vs_loc"][lid][key].values())) for lid in lays], dtype=float)
            col = {"named": "#2563eb", "old-spot": "#dc2626", "other": "#a3a3a3", "elsewhere": "#a3a3a3",
                   "none": "#e5e7eb", "still held": "#fde68a", "no grasp": "#e5e7eb"}[c]  # fmt: skip
            if key == "descent":
                col = {"named": "#2563eb", "old-spot": "#dc2626"}[c]
            lab = {"named": "이름 붙은 것 (새 자리)", "old-spot": "옛 자리", "other": "다른 물체", "elsewhere": "그 밖",
                   "none": "안 잡음", "still held": "끝까지 들고 있음", "no grasp": "안 잡음"}[c]  # fmt: skip
            ax.bar(range(len(lays)), n / tot, bottom=b, color=col, label=lab)
            b += n / tot
        for i, lid in enumerate(lays):
            ax.text(i, 1.01, str(int(sum(summary["obj_vs_loc"][lid][key].values()))), ha="center", fontsize=6)
        ax.set_xticks(range(len(lays)), lays, fontsize=7)
        ax.set_ylim(0, 1.08)
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(out / "figures" / "object_vs_location.png")
    plt.close(fig)


def fig_fallback(summary: dict[str, Any], out: Path) -> None:
    cols = list(summary["fallback"])
    M = np.array([[summary["fallback"][c].get(k, 0) for k in range(1, 11)] for c in cols], dtype=float)
    fig, ax = plt.subplots(figsize=(6.5, 0.3 * len(cols) + 1.4), dpi=130)
    ax.imshow(M, cmap="Oranges", aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j]:
                ax.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=6)
    ax.set_xticks(range(10), [f"task {k}" for k in range(1, 11)], fontsize=7)
    ax.set_yticks(range(len(cols)), ["A100 원본" if c == "A100" else c for c in cols], fontsize=7)
    ax.set_title("조합 후보가 대신 한 학습 task (에피소드 수)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "figures" / "fallback_by_layout.png")
    plt.close(fig)


def video_index(rows: list[dict[str, Any]], out: Path) -> None:
    with open(out / "video_index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layout", "task", "init", "instruction", "outcome", "trained_tasks", "first_grasp", "grasp_class",
                    "place_class", "video"])  # fmt: skip
        for r in sorted(rows, key=lambda r: (LAYS.index(r["layout"]), r["task"], r["init"])):
            w.writerow([r["layout"], r["task"], r["init"], r["instruction"], r["outcome"], r["trained_tasks"],
                        r["first_grasp"], r.get("grasp_class"), r.get("place_class"), r["video"]])  # fmt: skip


def feasibility(raw: Path) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for m in (raw / "variants" / "libero_goal" / "generated").glob("*/manifest.json"):
        d = json.loads(m.read_text())
        lid, key = d["id"].split("_", 1)
        out.setdefault(lid, {})[key] = (d.get("feasibility") or {}).get("status", "not checked")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="/outputs/VLA-shortcut-exps/runs")
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    tg = json.loads((raw / "targets.json").read_text())
    rows = load_layout_runs(Path(args.runs_root), tg)
    print(f"{len(rows)} episodes")
    a100 = load_a100()
    feas = feasibility(raw)
    summary = tables(rows, a100, out, feas)
    fig_success(rows, a100, out, feas)
    fig_outcome_bars(rows, a100, out)
    fig_obj_vs_loc(summary, out)
    fig_fallback(summary, out)
    video_index(rows, out)
    (out / "tables" / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print((out / "tables" / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
