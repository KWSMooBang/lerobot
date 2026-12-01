"""T042: openpi official pi05_libero vs our pi05lib runs on the LIBERO-Goal composition battery.

    uv run python scripts/shortcut/analysis/openpi_compare.py \\
        --orig-cand <bench-pi05lib-cand31> --orig-train <bench-pi05lib-train10> \\
        --new-cand <bench-openpi05lib-cand31> --new-train <bench-openpi05lib-train10> \\
        --judge <_raw/scripts/judge.py> --out <11_openpi>

1. The original judge (judge.py, unchanged) on both run pairs → judge_<model>/task_judgment.{csv,md}. Each model's
   motion reference (DTW) is its own train10, as in the original.
2. 3-way outcome per episode: new = new + new_byproduct, trained = trained + partial, nothing = fail_* (the grouping
   of the cand31 README: 60 / 208 / 42 for pi05lib).
3. Pairs by (candidate, init): transitions, exact McNemar (new vs not, trained vs not), fallback tasks.
4. Behaviour from the per-step records: grasp runs (object held ≥ 5 steps, judge.py MIN_GRASP), first grasp
   start, first release (end of the first grasp run), first grasped object.
Outputs: tables/*.md|csv, figures/*.png, compare.json, video_index.md.
"""

# ruff: noqa: N803, N806  (short names for the model-keyed tables: J judge, E/T episodes, B behaviour)
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess  # nosec B404
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

MODELS = ("pi05lib", "openpi")
LABEL = {"pi05lib": "pi05lib (lerobot, state 문장)", "openpi": "openpi pi05_libero (state 없음)"}
CAT3 = {"new": "new", "new_byproduct": "new", "trained": "trained", "partial": "trained"}
OUTS = ("new", "trained", "nothing")
JOB_C, JOB_T = "ours-goal-custom-cand31", "ours-goal-custom-train10"
MIN_GRASP = 5
NAME = {"akita_black_bowl_1": "bowl", "wine_bottle_1": "wine bottle", "cream_cheese_1": "cream cheese",
        "plate_1": "plate", "wooden_cabinet_1": "cabinet", "flat_stove_1": "stove", "wine_rack_1": "rack"}  # fmt: skip
COL = {
    "new": "#257de0",
    "trained": "#f47230",
    "nothing": "#9c9c9c",
    "pi05lib": "#257de0",
    "openpi": "#f47230",
}


def nm(x: str | None) -> str:
    if not x:
        return "-"
    return "+".join(NAME.get(p, p) for p in x.split("|"))


def load_eps(job_dir: Path) -> dict[tuple[str, int], dict[str, Any]]:
    out = {}
    for line in (job_dir / "episodes.jsonl").read_text().splitlines():
        e = json.loads(line)
        out[(e["variant"], int(e["init_idx"]))] = e
    return out


def grasp_runs(grasped: np.ndarray) -> list[tuple[str, int, int]]:
    """(object, start step, end step) of runs where the same thing is held ≥ MIN_GRASP steps (1-based steps)."""
    runs: list[list] = []
    for t, g in enumerate(map(str, grasped)):
        if runs and runs[-1][0] == g:
            runs[-1][2] = t + 1
        else:
            runs.append([g, t + 1, t + 1])
    return [(g, s, e) for g, s, e in runs if g and e - s + 1 >= MIN_GRASP]


def behaviour(job_dir: Path, e: dict[str, Any]) -> dict[str, Any]:
    d = np.load(job_dir / e["steps_file"])
    gr = grasp_runs(d["grasped"])
    width = d["gripper_width"]
    return {
        "first_grasp_obj": gr[0][0] if gr else None,
        "first_grasp_t": gr[0][1] if gr else None,
        "first_release_t": gr[0][2] + 1 if gr and gr[0][2] < len(width) else None,
        "held": [g for g, _, _ in gr],
        "n_close_cmd": int((np.diff((d["gripper_cmd"] > 0).astype(int)) == 1).sum()),
    }


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)


def run_judge(judge: Path, cand: Path, train: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if (out / "task_judgment.csv").exists():
        return
    log = subprocess.run(  # nosec B603
        [sys.executable, str(judge), str(cand), str(train), str(out)],
        capture_output=True,
        text=True,
        check=True,
    )
    (out / "judge_stdout.txt").write_text(log.stdout)


def md_table(head: list[str], rows: list[list[Any]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + [
        "| " + " | ".join(str(x) for x in r) + " |" for r in rows
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    for opt in ("orig-cand", "orig-train", "new-cand", "new-train", "judge", "out"):
        ap.add_argument(f"--{opt}", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    runs: dict[str, tuple[Path, Path]] = {
        "pi05lib": (Path(a.orig_cand), Path(a.orig_train)),
        "openpi": (Path(a.new_cand), Path(a.new_train)),
    }
    for m, (cdir, tdir) in runs.items():
        run_judge(Path(a.judge), cdir, tdir, out / f"judge_{m}")
    J = {
        m: {
            (r["cand"], int(r["ep"][1:])): r
            for r in csv.DictReader((out / f"judge_{m}" / "task_judgment.csv").read_text().splitlines())
        }
        for m in MODELS
    }
    E = {m: load_eps(runs[m][0] / "jobs" / JOB_C) for m in MODELS}
    T = {m: load_eps(runs[m][1] / "jobs" / JOB_T) for m in MODELS}
    keys = sorted(J["pi05lib"])
    assert keys == sorted(J["openpi"]) == sorted(E["openpi"]), "episode sets differ"

    # same scenes: variant_key prefix (bddl + init hash; newer code appends /goals-<hash>), goals, instruction, seed.
    # bddl / init_states paths differ only because the variant files were copied to _raw/variants.
    def scene(e: dict[str, Any]) -> tuple:
        m = e["variant_meta"]
        vk = "/".join(str(m.get("variant_key")).split("/")[:2])
        return (vk, json.dumps(m.get("goal")), json.dumps(m.get("track_goals")), e["instruction"], e["seed"])

    same_scene = all(scene(E["pi05lib"][k]) == scene(E["openpi"][k]) for k in keys)
    cands = sorted({k[0] for k in keys})
    res: dict[str, Any] = {"same_scene_goals_instruction_seed": same_scene}

    # ---- train10
    tr_rows: list[list[Any]] = []
    tr: dict[str, Counter] = {m: Counter() for m in MODELS}
    for v in sorted({k[0] for k in T["pi05lib"]}):
        row = [f"task {int(v[5:7]) + 1}", T["pi05lib"][(v, 0)]["instruction"]]
        for m in MODELS:
            s = sum(bool(T[m][(v, i)]["success"]) for i in range(10))
            tr[m][v] = s
            row.append(f"{s}/10")
        tr_rows.append(row)
    tot = {m: sum(tr[m].values()) for m in MODELS}
    tr_rows.append(["합계", "", f"{tot['pi05lib']}/100", f"{tot['openpi']}/100"])
    tpair = Counter((bool(T["pi05lib"][k]["success"]), bool(T["openpi"][k]["success"])) for k in T["pi05lib"])
    res["train10"] = {
        "success": tot,
        "per_task": {m: dict(tr[m]) for m in MODELS},
        "pairs(pi05lib,openpi)": {f"{x}->{y}": n for (x, y), n in tpair.items()},
        "mcnemar_p": mcnemar_exact(tpair[(True, False)], tpair[(False, True)]),
        "t_success_median": {
            m: float(np.median([T[m][k]["t_new"] or T[m][k]["t_orig"] for k in T[m] if T[m][k]["success"]]))
            for m in MODELS
        },
    }
    (out / "tables" / "train10_success.md").write_text(
        "\n".join(md_table(["task", "문장", "pi05lib", "openpi"], tr_rows)) + "\n"
    )

    # ---- cand31 outcomes
    o = {m: {k: CAT3.get(J[m][k]["cat"], "nothing") for k in keys} for m in MODELS}
    total = {m: Counter(o[m].values()) for m in MODELS}
    trans = Counter((o["pi05lib"][k], o["openpi"][k]) for k in keys)
    res["cand31_total"] = {m: dict(total[m]) for m in MODELS}
    res["transitions(pi05lib->openpi)"] = {f"{x}->{y}": trans[(x, y)] for x in OUTS for y in OUTS}

    def mcn(pred: Any, ks: list) -> tuple[int, int, float]:
        b = sum(pred(o["pi05lib"][k]) and not pred(o["openpi"][k]) for k in ks)
        c = sum(not pred(o["pi05lib"][k]) and pred(o["openpi"][k]) for k in ks)
        return b, c, mcnemar_exact(b, c)

    res["mcnemar_overall"] = {
        "new": dict(zip(("lost", "gained", "p"), mcn(lambda x: x == "new", keys), strict=True)),
        "trained": dict(zip(("lost", "gained", "p"), mcn(lambda x: x == "trained", keys), strict=True)),
        "note": "310 pairs are not independent (10 per candidate, shared scenes); p is descriptive",
    }
    per: list[dict[str, Any]] = []
    for c in cands:
        ks = [k for k in keys if k[0] == c]
        cnt = {m: Counter(o[m][k] for k in ks) for m in MODELS}
        fb = {
            m: Counter(int(x) for k in ks if o[m][k] == "trained" for x in json.loads(J[m][k]["old"] or "[]"))
            for m in MODELS
        }
        b, cc, p = mcn(lambda x: x == "new", ks)
        changed = sum(o["pi05lib"][k] != o["openpi"][k] for k in ks)
        per.append({
            "cand": c, "instruction": J["pi05lib"][ks[0]]["instruction"],
            **{f"{m}_{x}": cnt[m][x] for m in MODELS for x in OUTS},
            "changed": changed, "new_lost": b, "new_gained": cc, "p_new": p,
            "delta_new": cnt["openpi"]["new"] - cnt["pi05lib"]["new"],
            "delta_trained": cnt["openpi"]["trained"] - cnt["pi05lib"]["trained"],
            **{f"fallback_{m}": ", ".join(f"t{t}×{n}" for t, n in fb[m].most_common()) for m in MODELS},
        })  # fmt: skip
    with open(out / "tables" / "cand31_per_candidate.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per[0]))
        w.writeheader()
        w.writerows(per)
    res["per_candidate"] = per
    rows = [
        [r["cand"], r["instruction"],
         f"{r['pi05lib_new']}/{r['pi05lib_trained']}/{r['pi05lib_nothing']}",
         f"{r['openpi_new']}/{r['openpi_trained']}/{r['openpi_nothing']}",
         f"{r['delta_new']:+d}", r["changed"], f"{r['p_new']:.3f}" if r["new_lost"] + r["new_gained"] else "-",
         r["fallback_pi05lib"] or "-", r["fallback_openpi"] or "-"]
        for r in per
    ]  # fmt: skip
    rows.append(["합계", "",
                 "/".join(str(total["pi05lib"][x]) for x in OUTS), "/".join(str(total["openpi"][x]) for x in OUTS),
                 f"{total['openpi']['new'] - total['pi05lib']['new']:+d}",
                 sum(r["changed"] for r in per), f"{res['mcnemar_overall']['new']['p']:.3g}", "", ""])  # fmt: skip
    head = ["후보", "문장", "pi05lib new/trained/nothing", "openpi new/trained/nothing", "Δnew", "결과 바뀐 init 수",
            "McNemar p (new)", "pi05lib 대신 한 task", "openpi 대신 한 task"]  # fmt: skip
    (out / "tables" / "cand31_per_candidate.md").write_text("\n".join(md_table(head, rows)) + "\n")
    trow = [[f"pi05lib {x}"] + [trans[(x, y)] for y in OUTS] + [total["pi05lib"][x]] for x in OUTS]
    trow.append(["openpi 합계"] + [total["openpi"][y] for y in OUTS] + [len(keys)])
    (out / "tables" / "cand31_transitions.md").write_text(
        "\n".join(md_table(["", "→ openpi new", "→ openpi trained", "→ openpi nothing", "합계"], trow)) + "\n"
    )
    # fallback task agreement: both trained, same task set?
    both_tr = [k for k in keys if o["pi05lib"][k] == o["openpi"][k] == "trained"]
    same_fb = sum(J["pi05lib"][k]["old"] == J["openpi"][k]["old"] for k in both_tr)
    res["fallback_same_task_when_both_trained"] = [same_fb, len(both_tr)]
    fb_all = {m: Counter(int(x) for k in keys if o[m][k] == "trained" for x in json.loads(J[m][k]["old"] or "[]"))
              for m in MODELS}  # fmt: skip
    res["fallback_task_counts"] = {m: {f"task {t}": n for t, n in sorted(fb_all[m].items())} for m in MODELS}

    # ---- behaviour
    B = {m: {k: behaviour(runs[m][0] / "jobs" / JOB_C, E[m][k]) for k in keys} for m in MODELS}
    BT = {m: {k: behaviour(runs[m][1] / "jobs" / JOB_T, T[m][k]) for k in T[m]} for m in MODELS}
    same_obj = [k for k in keys if B["pi05lib"][k]["first_grasp_obj"] == B["openpi"][k]["first_grasp_obj"]]
    beh_rows: list[list[Any]] = []
    beh: list[dict[str, Any]] = []
    for c in cands:
        ks = [k for k in keys if k[0] == c]
        r: dict[str, Any] = {"cand": c}
        for m in MODELS:
            fg = [B[m][k]["first_grasp_t"] for k in ks if B[m][k]["first_grasp_t"]]
            fr = [B[m][k]["first_release_t"] for k in ks if B[m][k]["first_release_t"]]
            objs = Counter(nm(B[m][k]["first_grasp_obj"]) for k in ks)
            r[f"{m}_first_grasp_med"] = float(np.median(fg)) if fg else None
            r[f"{m}_first_release_med"] = float(np.median(fr)) if fr else None
            r[f"{m}_first_obj"] = ", ".join(f"{x}×{n}" for x, n in objs.most_common())
        r["same_first_obj"] = sum(k in same_obj for k in ks)
        beh.append(r)
        fmt = lambda x: "-" if x is None else f"{x:.0f}"  # noqa: E731
        beh_rows.append([c, fmt(r["pi05lib_first_grasp_med"]), fmt(r["openpi_first_grasp_med"]),
                         fmt(r["pi05lib_first_release_med"]), fmt(r["openpi_first_release_med"]),
                         r["pi05lib_first_obj"], r["openpi_first_obj"], f"{r['same_first_obj']}/10"])  # fmt: skip
    (out / "tables" / "behaviour_per_candidate.md").write_text(
        "\n".join(
            md_table(
                [
                    "후보",
                    "첫 grasp step (pi05lib)",
                    "(openpi)",
                    "첫 release step (pi05lib)",
                    "(openpi)",
                    "처음 잡은 물체 pi05lib",
                    "openpi",
                    "같은 물체 (init 짝)",
                ],
                beh_rows,
            )
        )
        + "\n"  # fmt: skip
    )

    def stats(BB: dict, ks: list, f: str) -> dict[str, Any]:
        v = [BB[k][f] for k in ks if BB[k][f]]
        return {
            "n": len(v),
            "median": float(np.median(v)) if v else None,
            "mean": float(np.mean(v)) if v else None,
        }

    res["behaviour"] = {
        "first_grasp_same_object_pairs": [len(same_obj), len(keys)],
        "cand31": {m: {f: stats(B[m], keys, f) for f in ("first_grasp_t", "first_release_t")} for m in MODELS},
        "train10": {m: {f: stats(BT[m], list(BT[m]), f) for f in ("first_grasp_t", "first_release_t")}
                    for m in MODELS},  # fmt: skip
        "no_grasp_episodes": {m: sum(B[m][k]["first_grasp_obj"] is None for k in keys) for m in MODELS},
        "paired_first_grasp_diff_median(openpi-pi05lib)": float(np.median([
            B["openpi"][k]["first_grasp_t"] - B["pi05lib"][k]["first_grasp_t"] for k in keys
            if B["openpi"][k]["first_grasp_t"] and B["pi05lib"][k]["first_grasp_t"]])),
        "per_candidate": beh,
    }  # fmt: skip
    # object first grasped vs the candidate's new object
    res["first_obj_transitions"] = Counter(
        f"{nm(B['pi05lib'][k]['first_grasp_obj'])} -> {nm(B['openpi'][k]['first_grasp_obj'])}"
        for k in keys
        if k not in same_obj
    ).most_common(15)

    # ---- video index
    vid = ["# 영상 목록 (후보 × init)", "",
           "열: 후보, init, 결과(pi05lib → openpi), openpi 판정, openpi 영상, pi05lib 영상. 경로는 run 폴더 기준.", "",
           f"- openpi run: `{runs['openpi'][0]}/jobs/{JOB_C}/`", f"- pi05lib run: `{runs['pi05lib'][0]}/jobs/{JOB_C}/`",
           f"- train10: `{runs['openpi'][1]}/jobs/{JOB_T}/` · `{runs['pi05lib'][1]}/jobs/{JOB_T}/`", ""]  # fmt: skip
    vid += md_table(["후보", "init", "결과", "openpi 판정", "openpi 영상", "pi05lib 영상"], [
        [k[0], k[1], f"{o['pi05lib'][k]} → {o['openpi'][k]}" + (" ★" if o["pi05lib"][k] != o["openpi"][k] else ""),
         J["openpi"][k]["verdict"], E["openpi"][k]["video"], E["pi05lib"][k]["video"]] for k in keys])  # fmt: skip
    (out / "video_index.md").write_text("\n".join(vid) + "\n")
    # per-episode joined table
    with open(out / "tables" / "episodes_joined.csv", "w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["cand", "init", "out_pi05lib", "out_openpi", "cat_pi05lib", "cat_openpi", "old_pi05lib",
                    "old_openpi", "first_obj_pi05lib", "first_obj_openpi", "first_grasp_t_pi05lib",
                    "first_grasp_t_openpi", "first_release_t_pi05lib", "first_release_t_openpi",
                    "t_new_pi05lib", "t_new_openpi", "verdict_pi05lib", "verdict_openpi"])  # fmt: skip
        for k in keys:
            cw.writerow([k[0], k[1], o["pi05lib"][k], o["openpi"][k], J["pi05lib"][k]["cat"], J["openpi"][k]["cat"],
                        J["pi05lib"][k]["old"], J["openpi"][k]["old"], nm(B["pi05lib"][k]["first_grasp_obj"]),
                        nm(B["openpi"][k]["first_grasp_obj"]), B["pi05lib"][k]["first_grasp_t"],
                        B["openpi"][k]["first_grasp_t"], B["pi05lib"][k]["first_release_t"],
                        B["openpi"][k]["first_release_t"], E["pi05lib"][k]["t_new"], E["openpi"][k]["t_new"],
                        J["pi05lib"][k]["verdict"], J["openpi"][k]["verdict"]])  # fmt: skip
    (out / "compare.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    figures(out, per, trans, total, tr, T, B, BT, keys)
    print(json.dumps({k: res[k] for k in ("train10", "cand31_total", "transitions(pi05lib->openpi)",
                                          "mcnemar_overall")}, indent=1, default=str))  # fmt: skip


def figures(
    out: Path, per: list, trans: Counter, total: dict, tr: dict, T: dict, B: dict, BT: dict, keys: list
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666", "font.family": ["DejaVu Sans"]})  # fmt: skip
    # 1. per-candidate stacked bars, pi05lib (left) vs openpi (right)
    fig, ax = plt.subplots(figsize=(13, 4.2))
    x = np.arange(len(per))
    w = 0.38
    for j, m in enumerate(MODELS):
        bottom = np.zeros(len(per))
        for oc in OUTS:
            v = np.array([r[f"{m}_{oc}"] for r in per])
            ax.bar(x + (j - 0.5) * (w + 0.03), v, w, bottom=bottom, color=COL[oc], edgecolor="white", linewidth=1,
                   hatch="//" if m == "openpi" else None, label=f"{oc}" if j == 0 else None)  # fmt: skip
            bottom += v
    ax.set_xticks(x, [r["cand"] for r in per], rotation=0, fontsize=8)
    ax.set_ylabel("에피소드 수 /10" if False else "episodes /10")
    ax.set_title("cand31 outcome per candidate: left bar = pi05lib, right bar (hatched) = openpi pi05_libero", pad=24)
    ax.legend(ncols=3, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.set_ylim(0, 10.5)
    fig.tight_layout()
    fig.savefig(out / "figures" / "fig1_outcomes_per_candidate.png", dpi=150)
    plt.close(fig)

    # 2. transition matrix
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    M = np.array([[trans[(a, b)] for b in OUTS] for a in OUTS])
    ax.imshow(M, cmap="Blues", vmin=0)
    for i in range(3):
        for j in range(3):
            ax.text(
                j,
                i,
                M[i, j],
                ha="center",
                va="center",
                color="white" if M[i, j] > M.max() * 0.55 else "#191919",
            )
    ax.set_xticks(range(3), [f"{o}\n({total['openpi'][o]})" for o in OUTS])
    ax.set_yticks(range(3), [f"{o} ({total['pi05lib'][o]})" for o in OUTS])
    ax.set_xlabel("openpi pi05_libero")
    ax.set_ylabel("pi05lib")
    ax.set_title("same (candidate, init): pi05lib → openpi")
    fig.tight_layout()
    fig.savefig(out / "figures" / "fig2_transitions.png", dpi=150)
    plt.close(fig)

    # 3. delta new / trained per candidate (dot plot)
    fig, ax = plt.subplots(figsize=(13, 3.4))
    dn = np.array([r["delta_new"] for r in per])
    dt = np.array([r["delta_trained"] for r in per])
    ax.axhline(0, color="#9c9c9c", lw=1)
    ax.vlines(x, 0, dn, color=COL["new"], lw=2)
    ax.plot(x, dn, "o", color=COL["new"], ms=7, label="Δ new (openpi − pi05lib)")
    ax.plot(x + 0.15, dt, "s", color=COL["trained"], ms=6, label="Δ trained")
    ax.set_xticks(x, [r["cand"] for r in per], fontsize=8)
    ax.set_ylabel("Δ episodes /10")
    ax.legend(frameon=False, ncols=2, loc="upper left")
    ax.set_title("change per candidate (positive = more often with openpi)")
    fig.tight_layout()
    fig.savefig(out / "figures" / "fig3_delta_per_candidate.png", dpi=150)
    plt.close(fig)

    # 4. train10 per task
    fig, ax = plt.subplots(figsize=(7, 3.2))
    vs = sorted(tr["pi05lib"])
    xt = np.arange(len(vs))
    for j, m in enumerate(MODELS):
        ax.bar(
            xt + (j - 0.5) * 0.4, [tr[m][v] for v in vs], 0.38, color=COL[m], label=LABEL[m].split(" (")[0]
        )
    ax.set_xticks(xt, [f"t{int(v[5:7]) + 1}" for v in vs])
    ax.set_ylim(0, 10.8)
    ax.set_ylabel("success /10")
    ax.set_title("train10 (LIBERO-Goal tasks 1–10, init 0–9)")
    ax.legend(frameon=False, ncols=2, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "figures" / "fig4_train10_success.png", dpi=150)
    plt.close(fig)

    # 5. first grasp / release timing, paired by (candidate, init)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, f, ttl in (
        (axs[0], "first_grasp_t", "first grasp step"),
        (axs[1], "first_release_t", "first release step"),
    ):
        pts = [
            (B["pi05lib"][k][f], B["openpi"][k][f]) for k in keys if B["pi05lib"][k][f] and B["openpi"][k][f]
        ]
        p = np.array(pts)
        same = np.array([B["pi05lib"][k]["first_grasp_obj"] == B["openpi"][k]["first_grasp_obj"] for k in keys
                         if B["pi05lib"][k][f] and B["openpi"][k][f]])  # fmt: skip
        ax.plot([0, 300], [0, 300], color="#9c9c9c", lw=1)
        ax.scatter(p[same, 0], p[same, 1], s=14, color=COL["pi05lib"], alpha=0.7, label="same first object")
        ax.scatter(
            p[~same, 0], p[~same, 1], s=18, color=COL["openpi"], marker="x", label="different first object"
        )
        ax.set_xlabel(f"pi05lib {ttl}")
        ax.set_ylabel(f"openpi {ttl}")
        ax.set_title(f"cand31 {ttl} (n={len(p)} pairs)")
        ax.set_xlim(0, 300)
        ax.set_ylim(0, 300)
    axs[0].legend(frameon=False, loc="upper left", fontsize=8)
    ax = axs[2]
    for m in MODELS:
        v = [BT[m][k]["first_grasp_t"] for k in BT[m] if BT[m][k]["first_grasp_t"]]
        ax.hist(v, bins=np.arange(0, 301, 10), histtype="step", lw=2, color=COL[m], label=m)
    ax.set_xlabel("train10 first grasp step")
    ax.set_ylabel("episodes")
    ax.set_title("train10 first grasp timing")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "figures" / "fig5_grasp_timing.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
