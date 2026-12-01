"""T043 analysis: outcomes, per-candidate phase table, ② destination swaps, internal response around the switch.

    uv run python scripts/shortcut/analysis/instr_switch/analyze.py --runs-root /outputs/VLA-shortcut-exps/runs \
        --out /outputs/VLA-shortcut-exps/experiments/libero_goal_composition/12_instr_switch

Inputs: the five T043 runs bench-pi05lib-switch-{ab,ac,cb,cc,dst} (episodes.jsonl rows, steps npz, activation npz),
the original A100 cand31 run (reference C→C), the cand31 judge (_raw/scripts/judge.py) and, as the trained-task
reference for the activation trajectories, the LIBERO-PRO Goal "none" run of T023 (pi05lib, same recorder, 4090).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import textwrap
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
plt.rcParams["font.family"] = ["DejaVu Sans", "NanumGothic"]  # arrows from DejaVu, Hangul falls back to Nanum
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
from bench.ours.schedule import first_hold  # noqa: E402
from conditions import B_OBJ, CANDS, OBJ_SHORT, TRAIN, comp_conditions, dst_conditions  # noqa: E402

COMP = Path("/outputs/VLA-shortcut-exps/experiments/libero_goal_composition")
A100_RUN = COMP / "_raw/runs/bench-pi05lib-cand31/jobs/ours-goal-custom-cand31"
PRO_NONE = Path("/outputs/VLA-shortcut-exps/experiments/libero_pro/_raw/run/jobs/pro-goal-none")
GROUPS = ["CC", "AC", "CB", "AB", "DST"]
GROUP_KO = {"CC": "C→C (대조)", "AC": "A→C", "CB": "C→B", "AB": "A→B", "DST": "② X→Y"}
GCOL = {
    "CC": "#6b7280",
    "AC": "#2563eb",
    "CB": "#d97706",
    "AB": "#7c3aed",
    "DST": "#059669",
    "A100": "#9ca3af",
}
TASK_SEG = 3  # SEGMENTS index of the task sentence (serve/activations.py)
L_INSTR, H_INSTR = 16, 3  # T038: the expert head that reads the instruction
VEC_L = 2  # exp_vec layer index → expert layer 17
MIN_GRASP = 5


def load_judge() -> Any:
    spec = importlib.util.spec_from_file_location("cand31_judge", COMP / "_raw/scripts/judge.py")
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


JUDGE = load_judge()


def read_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def three_way(e: dict[str, Any], steps: dict[str, Any]) -> tuple[str, list[int], str]:
    """cand31 README outcome: new / trained (which tasks) / nothing, from the cand31 judge."""
    j = JUDGE.judge(e, steps)
    cat = j["cat"]
    if cat in ("new", "new_byproduct"):
        return "new", [], j["verdict"]
    if cat in ("trained", "partial"):
        return "trained", j["old"], j["verdict"]
    return "nothing", [], j["verdict"]


def grasp_runs(grasped: np.ndarray, start: int = 0) -> list[tuple[str, int, int]]:
    """(grasp string, start index, length) of runs ≥ MIN_GRASP from index `start` on."""
    out, i, n = [], start, len(grasped)
    while i < n:
        j = i
        while j < n and grasped[j] == grasped[i]:
            j += 1
        if grasped[i] and j - i >= MIN_GRASP:
            out.append((str(grasped[i]), i, j - i))
        i = j
    return out


def t_idx(task: int) -> str:
    return f"t{task - 1}"


def episode_row(e: dict[str, Any], jdir: Path, c: dict[str, Any], source: str) -> dict[str, Any]:
    st = np.load(jdir / e["steps_file"])
    grasped = st["grasped"]
    steps = {"grasped": grasped, "contacts": st["contacts"]}
    obj = c["object"]
    sw = e.get("instr_switch") or {}
    fire = first_hold(grasped, obj)  # offline twin (C→C / A100: the step a switch would have fired)
    switch_step = sw.get("switch_step") if sw else None
    final = e.get("goals_final") or {}
    r: dict[str, Any] = {
        "source": source, "group": c["group"], "name": c["name"], "cand": c.get("cand"), "init": e["init_idx"],
        "first": c["first"], "then": c["then"], "object": obj,
        "switched": bool(sw.get("switched")) if sw else None, "switch_step": switch_step,
        "switch_call": sw.get("call") if sw else None, "held_at_switch": sw.get("held_at_switch") if sw else None,
        "dropped_actions": sw.get("dropped_actions") if sw else None, "grasp_fire_step": fire,
        "video": str(jdir / e["video"]) if e.get("video") else None, "activations": e.get("activations"),
        "first_grasp": e.get("first_grasp_object"), "first_grasp_t": e.get("first_grasp_t"),
    }  # fmt: skip
    after = switch_step if switch_step is not None else fire
    held_end = obj in str(grasped[-1]).split("|") if len(grasped) else False
    if c["group"] == "DST":
        x, y = c["X"], c["Y"]
        at_y, at_x = bool(final.get(t_idx(y))), bool(final.get(t_idx(x)))
        reach = e.get("goals_reached") or {}
        r |= {"X": x, "Y": y, "at_Y": at_y, "at_X": at_x, "held_end": held_end,
              "ever_Y": reach.get(t_idx(y)) is not None, "ever_X": reach.get(t_idx(x)) is not None,
              "end": "Y (새 문장)" if at_y else "X (계속)" if at_x else "들고 있음" if held_end else "다른 곳"}  # fmt: skip
        r["outcome"] = "new" if at_y else "trained" if at_x else "nothing"
        r["trained_tasks"], r["verdict"] = [], r["end"]
        return r
    out, old, verdict = three_way(e, steps)
    r |= {"outcome": out, "trained_tasks": old, "verdict": verdict, "new_goal": bool(e.get("success_new"))}
    a_list, b_list = CANDS[c["cand"]][2], CANDS[c["cand"]][3]
    at_c = bool(e.get("final_success_new"))
    at_a = any(final.get(t_idx(a)) for a in a_list)
    b_done = {b: bool(final.get(t_idx(b))) for b in b_list}
    r |= {"at_C": at_c, "at_A": at_a, "held_end": held_end, "B_task_done": any(b_done.values())}
    r["end"] = "C·B 목적지" if at_c else "A 목적지" if at_a else "들고 있음" if held_end else "다른 곳"
    # after the (would-be) switch: release the target and grasp something else?
    nxt = None
    if after is not None:
        for s, _i, _k in grasp_runs(grasped, after):
            if obj not in s.split("|") and any(o in JUDGE.MOVABLE for o in s.split("|")):
                nxt = s
                break
    r["next_grasp"] = nxt
    b_obj = {B_OBJ[b] for b in b_list}
    r["went_for_B_obj"] = bool(nxt and any(o in nxt.split("|") for o in b_obj))
    return r


def load_runs(runs_root: Path) -> list[dict[str, Any]]:
    conds = {c["name"]: c for c in comp_conditions() + dst_conditions()}
    rows = []
    for grp in GROUPS:
        rd = runs_root / f"bench-pi05lib-switch-{grp.lower()}" / "jobs"
        for jdir in sorted(rd.glob("ours-goal-custom-*")):
            c = conds[jdir.name.removeprefix("ours-goal-custom-")]
            for e in read_jsonl(jdir / "episodes.jsonl"):
                rows.append(episode_row(e, jdir, c, "4090"))
    # the original A100 C→C (cand31, 2026-11-12) as a reference
    cc = {c["cand"]: c for c in comp_conditions() if c["group"] == "CC"}
    for e in read_jsonl(A100_RUN / "episodes.jsonl"):
        if e["variant"] in cc:
            r = episode_row(e, A100_RUN, cc[e["variant"]], "A100")
            r["group"] = "A100"
            rows.append(r)
    return rows


# ---------------------------------------------------------------- tables


def frac(rs: list[dict[str, Any]], key: str = "outcome", val: str = "new") -> str:
    return f"{sum(r[key] == val for r in rs)}/{len(rs)}" if rs else "–"


def tables(rows: list[dict[str, Any]], out: Path) -> dict[str, Any]:
    tdir = out / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    keys = [k for k in rows[0] if k not in ("verdict",)] + ["verdict"]
    allk = sorted({k for r in rows for k in r}, key=lambda k: (keys.index(k) if k in keys else 999, k))
    with open(tdir / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, allk)
        w.writeheader()
        w.writerows(rows)
    num: dict[str, Any] = {}
    # success per condition
    by = defaultdict(list)
    for r in rows:
        by[(r["group"], r["name"])].append(r)
    md = ["| 조건 묶음 | 조건 | 처음 문장 → 바꾼 문장 | 잡아서 바꿈 | 새 목표 (new) | 학습 task (trained) | 없음 | 학습 task 내역 |",
          "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    per_cond = {}
    for (g, name), rs in sorted(by.items(), key=lambda kv: (["A100", *GROUPS].index(kv[0][0]), kv[0][1])):
        tr = Counter(t for r in rs for t in r["trained_tasks"])
        sw = "–" if g in ("CC", "A100") else f"{sum(bool(r['switched']) for r in rs)}/{len(rs)}"
        then = rs[0]["then"] or "(안 바꿈)"
        md.append(f"| {GROUP_KO.get(g, 'A100 C→C (원래 실행)')} | {name} | {rs[0]['first']} → {then} | {sw} | "
                  f"{frac(rs)} | {frac(rs, val='trained')} | {frac(rs, val='nothing')} | "
                  f"{', '.join(f'task {t}×{k}' for t, k in sorted(tr.items()))} |")  # fmt: skip
        per_cond[f"{g}:{name}"] = {"n": len(rs), "new": sum(r["outcome"] == "new" for r in rs),
                                  "trained": sum(r["outcome"] == "trained" for r in rs),
                                  "switched": None if g in ("CC", "A100") else sum(bool(r["switched"]) for r in rs)}  # fmt: skip
    (tdir / "success_by_condition.md").write_text("\n".join(md) + "\n")
    num["per_condition"] = per_cond
    gsum = {}
    for g in ["A100", *GROUPS]:
        rs = [r for r in rows if r["group"] == g]
        gsum[g] = {"n": len(rs), "new": sum(r["outcome"] == "new" for r in rs),
                   "trained": sum(r["outcome"] == "trained" for r in rs),
                   "nothing": sum(r["outcome"] == "nothing" for r in rs),
                   "switched": sum(bool(r["switched"]) for r in rs) if g not in ("CC", "A100") else None}  # fmt: skip
    num["per_group"] = gsum

    # phase table per candidate
    md = ["| 후보 | C 문장 | A100 C→C | C→C | A→C | C→B | A→B |", "|---|---|---|---|---|---|---|"]
    phase = {}
    for cand, (ctext, _obj, a_list, b_list, _o) in CANDS.items():
        cell = {}
        for g in ["A100", "CC", "AC", "CB", "AB"]:
            rs = [r for r in rows if r["group"] == g and r["cand"] == cand]
            parts = []
            for name in sorted({r["name"] for r in rs}):
                sub = [r for r in rs if r["name"] == name]
                lab = name.removeprefix(f"{cand}-")
                parts.append((lab, sum(r["outcome"] == "new" for r in sub), len(sub)))
            cell[g] = parts
        phase[cand] = {g: [{"cond": lab, "new": k, "n": n} for lab, k, n in v] for g, v in cell.items()}

        def fmt(parts: list[tuple[str, int, int]], show: bool) -> str:
            if not parts:
                return "–"
            if len(parts) == 1 or not show:
                return " · ".join(f"{k}/{n}" for _, k, n in parts)
            return " · ".join(f"{lab.replace('-c', '').replace('c-', '')} {k}/{n}" for lab, k, n in parts)

        md.append(f"| {cand} | {ctext} (A {','.join(map(str, a_list))} · B {','.join(map(str, b_list))}) | "
                  f"{fmt(cell['A100'], False)} | {fmt(cell['CC'], False)} | {fmt(cell['AC'], True)} | "
                  f"{fmt(cell['CB'], True)} | {fmt(cell['AB'], True)} |")  # fmt: skip
    (tdir / "phase_table.md").write_text("\n".join(md) + "\n")
    num["phase"] = phase

    # A→B / C→B: where the held object ends, release → B's object
    md = ["| 조건 | 바꿈 | 끝 위치: C·B 목적지 / A 목적지 / 들고 있음 / 다른 곳 | B task 자체 달성 | 바꾼 뒤 놓고 다른 물체 잡음 (B 물체) | 다음에 잡은 물체 |",
          "|---|---|---|---|---|---|"]  # fmt: skip
    for g in ("AB", "CB", "AC", "CC"):
        for name in sorted({r["name"] for r in rows if r["group"] == g}):
            rs = [r for r in rows if r["name"] == name and r["group"] == g]
            sw = [r for r in rs if r["switched"]] if g != "CC" else [r for r in rs if r["grasp_fire_step"]]
            ends = Counter(r["end"] for r in sw)
            nxt = Counter(OBJ_SHORT.get(r["next_grasp"], r["next_grasp"]) for r in sw if r["next_grasp"])
            md.append(f"| {GROUP_KO[g]} {name} | {len(sw)}/{len(rs)} | "
                      f"{ends['C·B 목적지']} / {ends['A 목적지']} / {ends['들고 있음']} / {ends['다른 곳']} | "
                      f"{sum(r['B_task_done'] for r in rs)} | {sum(r['next_grasp'] is not None for r in sw)} "
                      f"({sum(r['went_for_B_obj'] for r in sw)}) | {', '.join(f'{k}×{v}' for k, v in nxt.items())} |")  # fmt: skip
    (tdir / "destination_after_switch.md").write_text("\n".join(md) + "\n")

    # ② destination swap
    md = ["| X → Y | 물체 | 바꿈 | 끝: Y 목적지 (새 문장 따름) | X 목적지 (계속) | 들고 있음 | 다른 곳 | 한 번이라도 Y 도달 |",
          "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    dst = {}
    for c in dst_conditions():
        rs = [r for r in rows if r["name"] == c["name"]]
        if not rs:
            continue
        sw = [r for r in rs if r["switched"]]
        e = Counter(r["end"] for r in sw)
        dst[c["name"]] = {"n": len(rs), "switched": len(sw), **{k: e[k] for k in ("Y (새 문장)", "X (계속)", "들고 있음", "다른 곳")},
                          "ever_Y": sum(r["ever_Y"] for r in sw)}  # fmt: skip
        md.append(f"| {c['X']} → {c['Y']} ({DEST_KO[c['X']]} → {DEST_KO[c['Y']]}) | {OBJ_SHORT[c['object']]} | "
                  f"{len(sw)}/{len(rs)} | {e['Y (새 문장)']} | {e['X (계속)']} | {e['들고 있음']} | {e['다른 곳']} | "
                  f"{sum(r['ever_Y'] for r in sw)} |")  # fmt: skip
    tot = {
        k: sum(v[k] for v in dst.values())
        for k in ("n", "switched", "Y (새 문장)", "X (계속)", "들고 있음", "다른 곳", "ever_Y")
    }
    md.append(f"| 합계 | | {tot['switched']}/{tot['n']} | {tot['Y (새 문장)']} | {tot['X (계속)']} | {tot['들고 있음']} | "
              f"{tot['다른 곳']} | {tot['ever_Y']} |")  # fmt: skip
    (tdir / "dst_swap.md").write_text("\n".join(md) + "\n")
    num["dst"] = dst | {"total": tot}

    # machine check: C→C here vs A100, paired by init
    pairs = []
    for cand in CANDS:
        a = {r["init"]: r for r in rows if r["group"] == "A100" and r["cand"] == cand}
        b = {r["init"]: r for r in rows if r["group"] == "CC" and r["cand"] == cand}
        for i in sorted(set(a) & set(b)):
            pairs.append((a[i]["outcome"], b[i]["outcome"]))
    num["cc_vs_a100"] = {"pairs": len(pairs), "same_outcome": sum(x == y for x, y in pairs),
                         "new_a100": sum(x == "new" for x, _ in pairs), "new_4090": sum(y == "new" for _, y in pairs),
                         "new_only_a100": sum(x == "new" and y != "new" for x, y in pairs),
                         "new_only_4090": sum(y == "new" and x != "new" for x, y in pairs)}  # fmt: skip
    return num


DEST_KO = {2: "스토브", 3: "캐비닛 위", 5: "캐비닛 위", 9: "접시", 10: "선반"}


# ---------------------------------------------------------------- figures: outcomes


OUT_COL = {"new": "#16a34a", "trained": "#f59e0b", "nothing": "#d1d5db"}


def fig_grid(rows: list[dict[str, Any]], out: Path) -> None:
    """Per candidate: rows = conditions, columns = init 0–9, color = outcome, × = no switch."""
    fig, axes = plt.subplots(2, 4, figsize=(17, 9.5))
    for ax, cand in zip(axes.flat, CANDS, strict=True):
        names = []
        for g in ["A100", "CC", "AC", "CB", "AB"]:
            names += sorted({(g, r["name"]) for r in rows if r["group"] == g and r["cand"] == cand})
        for y, (g, name) in enumerate(names):
            for r in (r for r in rows if r["group"] == g and r["name"] == name):
                ax.add_patch(plt.Rectangle((r["init"], y), 0.92, 0.85, color=OUT_COL[r["outcome"]]))
                if g in ("AC", "CB", "AB") and not r["switched"]:
                    ax.text(r["init"] + 0.46, y + 0.45, "×", ha="center", va="center", fontsize=9)
        labels = [
            ("A100 C→C" if g == "A100" else f"{GROUP_KO[g]}  {n.removeprefix(cand + '-')}") for g, n in names
        ]
        ax.set_yticks(np.arange(len(names)) + 0.42, labels, fontsize=8)
        ax.set_xticks(np.arange(10) + 0.46, range(10), fontsize=8)
        ax.set_xlim(0, 10)
        ax.set_ylim(len(names), 0)
        ax.set_title(f"{cand}: {CANDS[cand][0]}", fontsize=9)
        ax.set_xlabel("init", fontsize=8)
        for s in ax.spines.values():
            s.set_visible(False)
    hs = [plt.Rectangle((0, 0), 1, 1, color=c) for c in OUT_COL.values()]
    fig.legend(
        hs, ["새 목표 (new)", "학습 task (trained)", "없음 (nothing)"], loc="lower center", ncol=3, fontsize=9
    )
    fig.suptitle("후보별 · 조건별 · init 별 결과 (× = 대상 물체를 못 잡아 지시문이 안 바뀜)", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(out / "fig1_outcome_grid.png", dpi=130)
    plt.close(fig)


def fig_phase_bars(rows: list[dict[str, Any]], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.2))
    gs = ["A100", "CC", "AC", "CB", "AB"]
    w = 0.16
    for k, g in enumerate(gs):
        vals = []
        for cand in CANDS:
            rs = [r for r in rows if r["group"] == g and r["cand"] == cand]
            vals.append(np.mean([r["outcome"] == "new" for r in rs]) if rs else np.nan)
        x = np.arange(len(CANDS)) + (k - 2) * w
        ax.bar(x, vals, w, color=GCOL[g], label="A100 C→C (원래)" if g == "A100" else GROUP_KO[g])
    ax.set_xticks(
        np.arange(len(CANDS)),
        [f"{c}\n{chr(10).join(textwrap.wrap(CANDS[c][0].removeprefix('put the '), 18))}" for c in CANDS],
        fontsize=8,
    )
    ax.set_ylabel("새 목표 달성 비율")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, ncol=5, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("후보별 새 목표 달성: 어느 단계에서 막히나 (A·B 가 여러 개면 합침)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig2_phase_bars.png", dpi=130)
    plt.close(fig)


def fig_dst(rows: list[dict[str, Any]], out: Path) -> None:
    cs = [c for c in dst_conditions() if any(r["name"] == c["name"] for r in rows)]
    cols = {"Y (새 문장)": "#16a34a", "X (계속)": "#f59e0b", "들고 있음": "#60a5fa", "다른 곳": "#d1d5db"}
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, c in enumerate(cs):
        rs = [r for r in rows if r["name"] == c["name"]]
        left = 0
        for lab, col in cols.items():
            k = sum(r["switched"] and r["end"] == lab for r in rs)
            ax.barh(i, k, left=left, color=col, label=lab if i == 0 else None)
            left += k
        ax.barh(i, sum(not r["switched"] for r in rs), left=left, color="white", edgecolor="#9ca3af", hatch="//",
                label="못 잡음 (안 바뀜)" if i == 0 else None)  # fmt: skip
    ax.set_yticks(range(len(cs)), [f"{c['X']}→{c['Y']}  {OBJ_SHORT[c['object']]}: {DEST_KO[c['X']]} → {DEST_KO[c['Y']]}"
                                   for c in cs], fontsize=8)  # fmt: skip
    ax.invert_yaxis()
    ax.set_xlabel("에피소드 수 (/10)")
    ax.legend(fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("② 학습 task 안 목적지 바꾸기: 잡은 뒤 새 문장을 따르나 (끝 상태)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig3_dst_swap.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- internal response


def pro_reference() -> tuple[np.ndarray, np.ndarray]:
    """T023 LIBERO-PRO Goal none (training sentences, original inits): expert L17 vectors of every call + task (1–10)."""
    xs, ys = [], []
    for e in read_jsonl(PRO_NONE / "episodes.jsonl"):
        p = e.get("activations")
        if not p or not Path(p).exists():
            continue
        v = np.load(p)["exp_vec"][:, :, VEC_L].astype(np.float32).mean(1)
        xs.append(v)
        ys += [e["task_id"] + 1] * len(v)
    return np.concatenate(xs), np.asarray(ys)


def rel_calls(r: dict[str, Any], d: Any) -> tuple[np.ndarray, int | None]:
    """Env step of every recorded call and the index of the anchor call (first call with the new sentence; for
    episodes without a switch: first call at or after the offline grasp fire step)."""
    calls = r.get("_calls")
    # npz `t` = call × n_action_steps: wrong after a switch (the new call comes early) → the worker's instr_calls
    t = np.asarray([c["t"] for c in calls]) if calls is not None else np.asarray(d["t"])
    anchor_step = r["switch_step"] if r["switched"] else r["grasp_fire_step"]
    if anchor_step is None:
        return t, None
    k = np.nonzero(t >= anchor_step)[0]
    return t, (int(k[0]) if len(k) else None)


def internal(rows: list[dict[str, Any]], out: Path, runs_root: Path) -> dict[str, Any]:
    num: dict[str, Any] = {}
    ref_x, ref_y = pro_reference()
    mu, sd = ref_x.mean(0), ref_x.std(0) + 1e-6
    refz = (ref_x - mu) / sd
    refz /= np.linalg.norm(refz, axis=1, keepdims=True)
    W = range(-4, 8)  # calls relative to the anchor  # noqa: N806
    acc: dict[str, dict[str, list[list[float]]]] = {g: defaultdict(lambda: [[] for _ in W]) for g in GROUPS}
    calls_by_ep = {}
    for grp in GROUPS:
        rd = runs_root / f"bench-pi05lib-switch-{grp.lower()}" / "jobs"
        for jdir in rd.glob("ours-goal-custom-*"):
            for e in read_jsonl(jdir / "episodes.jsonl"):
                calls_by_ep[(jdir.name.removeprefix("ours-goal-custom-"), e["init_idx"])] = e.get(
                    "instr_calls"
                )
    for r in rows:
        g = r["group"]
        if g not in GROUPS or not r.get("activations") or not Path(r["activations"]).exists():
            continue
        r["_calls"] = calls_by_ep.get((r["name"], r["init"]))
        d = np.load(r["activations"])
        t, k0 = rel_calls(r, d)
        if k0 is None:
            continue
        n = len(d["attn_head"])
        if r["_calls"] is not None and len(r["_calls"]) != n:
            raise RuntimeError(f"{r['name']} i{r['init']}: {len(r['_calls'])} calls vs {n} recorded")
        if r["_calls"] is not None:  # the recorded prompt must carry the sentence the worker sent
            for c, p in zip(r["_calls"], d["prompt"], strict=True):
                if f"Task: {c['instruction']}" not in str(p):
                    raise RuntimeError(f"{r['name']} i{r['init']} call {c['call']}: prompt {p!r}")
        share = d["attn_head"][:, :, :, TASK_SEG]  # (C, L, H)
        h3 = share[:, L_INSTR, H_INSTR]
        mask = np.ones(share.shape[1:], bool)
        mask[L_INSTR, H_INSTR] = False
        others = share[:, mask].mean(1)
        ntok = d["seg_ntok"][:, TASK_SEG]
        v = d["exp_vec"][:, :, VEC_L].astype(np.float32).mean(1)
        z = (v - mu) / sd
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        sim = z @ refz.T  # cosine to every reference call
        knn = np.argsort(-sim, axis=1)[:, :15]
        votes = ref_y[knn]
        if g == "DST":
            ta, tb = r["first_task"], r["then_task"]
        else:
            ta, tb = CANDS[r["cand"]][2], CANDS[r["cand"]][3]
        near_a = np.isin(votes, ta).mean(1)
        near_b = np.isin(votes, tb).mean(1)
        step = np.r_[np.nan, np.linalg.norm(np.diff(z, axis=0), axis=1)]
        for i, w in enumerate(W):
            k = k0 + w
            if 0 <= k < n:
                for key, val in (("h3", h3[k]), ("others", others[k]), ("ntok", ntok[k]), ("near_a", near_a[k]),
                                 ("near_b", near_b[k]), ("step", step[k])):  # fmt: skip
                    acc[g][key][i].append(float(val))
        r["near_a_pre"] = float(near_a[max(0, k0 - 3) : k0].mean()) if k0 > 0 else None
        r["near_b_post"] = float(near_b[k0 : k0 + 3].mean())
        r["near_a_post"] = float(near_a[k0 : k0 + 3].mean())
        r.pop("_calls", None)
    # per condition: does the internal state go to B / Y right after the switch, and does the behaviour follow?
    md = [
        "| 조건 | n | 바꾸기 전 A(X) 쪽 | 바꾼 뒤 3 호출 A(X) 쪽 | 바꾼 뒤 3 호출 B(Y) 쪽 | 새 목표 |",
        "|---|---|---|---|---|---|",
    ]
    per = {}
    for name in sorted({r["name"] for r in rows if "near_b_post" in r and r["group"] != "A100"}):
        rs = [r for r in rows if r["name"] == name and "near_b_post" in r and r["group"] != "A100"]
        pre = [r["near_a_pre"] for r in rs if r["near_a_pre"] is not None]
        per[name] = {
            "n": len(rs),
            "near_a_pre": float(np.mean(pre)) if pre else None,
            "near_a_post": float(np.mean([r["near_a_post"] for r in rs])),
            "near_b_post": float(np.mean([r["near_b_post"] for r in rs])),
            "new": sum(r["outcome"] == "new" for r in rs),
        }
        p = per[name]
        pre_s = "–" if p["near_a_pre"] is None else f"{p['near_a_pre']:.2f}"
        md.append(
            f"| {GROUP_KO[rs[0]['group']]} {name} | {p['n']} | {pre_s} | {p['near_a_post']:.2f} | "
            f"{p['near_b_post']:.2f} | {p['new']}/{p['n']} |"
        )
    (out.parent / "tables" / "internal_by_condition.md").write_text("\n".join(md) + "\n")
    num["per_condition"] = per
    mean = {
        g: {key: [float(np.nanmean(x)) if x else np.nan for x in v] for key, v in d_.items()}
        for g, d_ in acc.items()
    }
    cnt = {g: [len(x) for x in d_["h3"]] for g, d_ in acc.items() if "h3" in d_}
    num["window"] = list(W)
    num["mean"] = mean
    num["n"] = cnt

    fig, axs = plt.subplots(1, 4, figsize=(18, 3.8))
    for g in GROUPS:
        if "h3" not in mean[g]:
            continue
        lab = GROUP_KO[g]
        axs[0].plot(W, mean[g]["h3"], "-o", ms=3, color=GCOL[g], label=lab)
        axs[1].plot(W, mean[g]["others"], "-o", ms=3, color=GCOL[g], label=lab)
        axs[2].plot(W, mean[g]["step"], "-o", ms=3, color=GCOL[g], label=lab)
        axs[3].plot(W, mean[g]["near_a"], "-o", ms=3, color=GCOL[g], label=f"{lab}: A(X)")
        axs[3].plot(W, mean[g]["near_b"], "--", color=GCOL[g], label=f"{lab}: B(Y)")
    titles = ["동작 담당 L16 H3 의 지시문 몫", "나머지 143 head 평균 지시문 몫",
              "호출 사이 상태 이동 크기 (L17, 정규화)", "가까운 학습 task (kNN 15): 실선 A/X, 점선 B/Y"]  # fmt: skip
    for ax, ti in zip(axs, titles, strict=True):
        ax.axvline(0, color="k", lw=0.8, ls=":")
        ax.set_title(ti, fontsize=9)
        ax.set_xlabel("바꾼 뒤 첫 호출 = 0 (C→C: 잡은 뒤 첫 호출)", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].legend(fontsize=7)
    axs[3].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "fig4_internal_switch.png", dpi=130)
    plt.close(fig)
    return num


# ---------------------------------------------------------------- videos


def video_index(rows: list[dict[str, Any]], out: Path) -> None:
    with open(out / "video_index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "group",
                "name",
                "init",
                "first",
                "then",
                "switched",
                "switch_step",
                "outcome",
                "end",
                "verdict",
                "video",
            ]
        )
        for r in sorted(rows, key=lambda r: (r["group"], r["name"], r["init"])):
            w.writerow([r["group"], r["name"], r["init"], r["first"], r["then"], r["switched"], r["switch_step"],
                        r["outcome"], r.get("end"), r["verdict"], r["video"]])  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", type=Path, default=Path("/outputs/VLA-shortcut-exps/runs"))
    ap.add_argument("--out", type=Path, default=COMP / "12_instr_switch")
    ap.add_argument("--no-internal", action="store_true")
    a = ap.parse_args()
    rows = load_runs(a.runs_root)
    for r in rows:
        if r["group"] == "DST":
            r["first_task"], r["then_task"] = [r["X"]], [r["Y"]]
    figs = a.out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    num = tables(rows, a.out)
    fig_grid(rows, figs)
    fig_phase_bars(rows, figs)
    fig_dst(rows, figs)
    if not a.no_internal:
        num["internal"] = internal(rows, figs, a.runs_root)
    video_index(rows, a.out)
    num["n_episodes"] = {g: sum(r["group"] == g for r in rows) for g in ["A100", *GROUPS]}
    num["switch_steps"] = {
        g: [r["switch_step"] for r in rows if r["group"] == g and r["switched"]] for g in GROUPS
    }
    num["train_sentences"] = TRAIN
    (a.out / "numbers.json").write_text(json.dumps(num, indent=1, ensure_ascii=False, default=str))
    print(
        json.dumps(
            {k: num[k] for k in ("per_group", "cc_vs_a100", "n_episodes")}, indent=1, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
