"""T044 stage 1 previews: per layout the agentview + wrist frames at init 0 (policy view = robot at the top),
a top-down sketch (old → new positions, footprints, the stove_front goal region), the realized poses and the
feasibility table; previews/index.md and one overview image with all 16 layouts.

    uv run python scripts/shortcut/analysis/layout/previews.py --root <exp>/_raw --out <exp>/previews
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from variants import preview as vpreview  # noqa: E402  (CPU EGL before LIBERO / common.py)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from layouts import FIXTURES, ORIG, ORIG_FRONT, ORIG_YAW, OBJECT, PRO_NAME  # noqa: E402

SIDE = 360
LAYS = ["L00", "P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08", "P09", "N1", "N2", "N3", "N4", "N5", "N6"]
COLORS = {
    "plate": "#d62728",
    "bowl": "#555555",
    "wine bottle": "#2ca02c",
    "cream cheese": "#1f77b4",
    "stove": "#ff7f0e",
    "cabinet": "#8c564b",
    "wine rack": "#9467bd",
}
PRO_YAML = Path(
    "/workspace/VLA-shortcut-exps/.claude/worktrees/sc-libero-pro/.venvs/libero_pro_src/libero_ood/ood_spatial_relation.yaml"
)


def render(job: dict[str, Any]) -> dict[str, Any]:
    from lerobot.envs.libero import LiberoEnv, _get_suite
    from variants.generate import lib, load_init_states

    lib()
    env = LiberoEnv(_get_suite("libero_goal"), 8, "libero_goal", obs_type="pixels_agent_pos",
                    observation_height=SIDE, observation_width=SIDE)  # fmt: skip
    if job.get("bddl"):
        env._task_bddl_file = job["bddl"]
        env._init_states = load_init_states(job["init_states"])
    env.init_state_id = 0
    obs, _ = env.reset(seed=0)
    inner = env._env.env
    import scene

    fp = scene.footprints(inner)
    ps = scene.poses(inner)
    env.close()
    views = [np.ascontiguousarray(obs["pixels"][k][::-1, ::-1]) for k in ("image", "image2")]
    np.save(job["out"], np.concatenate(views, axis=1))
    return {"id": job["id"], "footprints": fp, "poses": ps}


def sketch(lid: str, lay: dict[str, Any], fp: dict[str, list[float]], out: Path) -> None:
    """Top-down, oriented like the policy view: robot (−x) at the top, +y to the left."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, Rectangle

    def P(x: float, y: float) -> tuple[float, float]:  # table (x, y) → plot (h, v): h = −y, v = −x
        return -y, -x

    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=110)
    ax.add_patch(Rectangle(P(0.5, 0.6), 1.2, 1.0, fill=False, ec="#999", lw=1, ls=":"))
    ax.text(*P(-0.47, 0.0), "robot side (top of camera image)", ha="center", va="bottom", fontsize=7, color="#666")
    inv = {v: k for k, v in OBJECT.items()}
    for name, (x0, y0, x1, y1) in fp.items():
        short = inv.get(name)
        if short is None:
            continue
        h0, v0 = P(x1, y1)
        ax.add_patch(Rectangle((h0, v0), y1 - y0, x1 - x0, fc=COLORS[short], alpha=0.18, ec=COLORS[short], lw=0.8))
    for short, (ox, oy) in ORIG.items():
        nx, ny = lay["pos"][short]
        c = COLORS[short]
        ax.plot(*P(ox, oy), marker="o", mfc="none", mec=c, ms=8, mew=1.2)
        ax.plot(*P(nx, ny), marker="o", color=c, ms=6)
        if (nx, ny) != (ox, oy):
            ax.add_patch(FancyArrowPatch(P(ox, oy), P(nx, ny), arrowstyle="->", mutation_scale=10, color=c, lw=1.2))
        label = short + (f" (yaw {math.degrees(lay['yaw'][short]):.0f}°)" if short in FIXTURES and abs(
            lay["yaw"][short] - ORIG_YAW[short]) > 1e-6 else "")  # fmt: skip
        ax.text(*P(nx - 0.025, ny), label, fontsize=7, color=c, ha="center", va="bottom")
    for (fx, fy), style, lab in [(ORIG_FRONT, ":", "front of stove (old)"), (lay["front"], "-", "front of stove")]:
        if style == ":" and not lay["front_moved"]:
            continue
        h, v = P(fx + 0.04, fy + 0.04)
        ax.add_patch(Rectangle((h, v), 0.08, 0.08, fill=False, ec="#e377c2", ls=style, lw=1.2))
        ax.text(h + 0.04, v - 0.005, lab, fontsize=6, color="#e377c2", ha="center", va="top")
    ax.set_xlim(-0.62, 0.62)
    ax.set_ylim(-0.55, 0.55)
    ax.set_aspect("equal")
    ax.set_xticks([-0.4, -0.2, 0, 0.2, 0.4], ["y=+0.4", "+0.2", "0", "−0.2", "−0.4"], fontsize=6)
    ax.set_yticks([-0.4, -0.2, 0, 0.2, 0.4], ["x=+0.4", "+0.2", "0", "−0.2", "−0.4"], fontsize=6)
    ax.set_title(f"{lid}: {lay['title']}\n○ old  ● new  shaded = footprint at init 0", fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def label(img: np.ndarray, text: str) -> np.ndarray:
    bar = np.full((26, img.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.concatenate([bar, img], axis=0)


def pro_mapping() -> list[dict[str, str]]:
    import yaml

    from layouts import PRO_SWAPS

    d = yaml.safe_load(PRO_YAML.read_text())["libero_goal"]
    inv = {tuple(sorted(v)): k for k, v in PRO_SWAPS.items()}
    rows = []
    for task, objs in d.items():
        for a, bs in objs.items():
            for b in bs:
                rows.append({"task": task, "object": a, "swap_with": b,
                             "layout": inv[tuple(sorted((PRO_NAME[a], PRO_NAME[b])))]})  # fmt: skip
    return rows


def feasibility(vroot: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """{layout: {task key: {status, trials, goal_at_init}}} from the built manifests."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for m in sorted((vroot / "libero_goal" / "generated").glob("*/manifest.json")):
        d = json.loads(m.read_text())
        lid, key = d["id"].split("_", 1)
        f = d.get("feasibility") or {}
        out.setdefault(lid, {})[key] = {
            "status": f.get("status", "not checked"),
            "trials": f.get("trials", ""),
            "goal_at_init": f.get("goal_at_init"),
            "instruction": d["instruction"],
            "goal": " ∧ ".join(" ".join(g) for g in d["goal"]),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="<exp>/_raw (layouts/, variants/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    from layouts import layouts as all_layouts

    sys.path.insert(0, str(HERE))
    import build as B

    lays = all_layouts(B.P09_SHIFT, B.ADJUST)
    root, out = Path(args.root), Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "sketch").mkdir(parents=True, exist_ok=True)
    jobs = []
    for lid in LAYS:
        j: dict[str, Any] = {"id": lid, "out": str(out / "frames" / f"{lid}.npy")}
        if lid != "L00":
            j["bddl"] = str(root / "layouts" / lid / f"{lid}.bddl")
            j["init_states"] = str(root / "layouts" / lid / "init_states.npy")
        jobs.append(j)
    res = {}
    with mp.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
        for r in pool.imap_unordered(render, jobs):
            res[r["id"]] = r
    feas = feasibility(root / "variants")
    tasks = list(next(iter(feas.values())).keys()) if feas else []
    tiles = []
    poses_rows = []
    for lid in LAYS:
        lay = lays[lid]
        img = np.load(out / "frames" / f"{lid}.npy")
        cv2.imwrite(str(out / "frames" / f"{lid}_agentview_wrist.png"), img[:, :, ::-1])
        sketch(lid, lay, res[lid]["footprints"], out / "sketch" / f"{lid}.png")
        ascii_title = lay["title"].replace("↔", "<->").replace("→", "->").replace("°", " deg")
        tiles.append(label(img[:, :SIDE], f"{lid} {ascii_title}"[:44]))
        meta = json.loads((root / "layouts" / lid / "layout.json").read_text()) if lid != "L00" else None
        for short, name in OBJECT.items():
            if meta:
                xy = np.array([p[name]["xy"] for p in meta["poses"]])
                yaw = [p[name]["yaw_deg"] for p in meta["poses"]]
            else:
                xy = np.array([res[lid]["poses"][name]["xy"]])
                yaw = [res[lid]["poses"][name]["yaw_deg"]]
            poses_rows.append({
                "layout": lid, "object": short, "target_x": lay["pos"][short][0], "target_y": lay["pos"][short][1],
                "orig_x": ORIG[short][0], "orig_y": ORIG[short][1],
                "real_x_mean": round(float(xy[:, 0].mean()), 3), "real_y_mean": round(float(xy[:, 1].mean()), 3),
                "real_max_dev_cm": round(float(np.max(np.linalg.norm(xy - np.array(lay["pos"][short]), axis=1))) * 100, 1),
                "yaw_deg": yaw[0], "n_inits": len(xy),
            })  # fmt: skip
    for k in range(0, 16, 4):
        pass
    grid = np.concatenate([np.concatenate(tiles[r * 4 : r * 4 + 4], axis=1) for r in range(4)], axis=0)
    cv2.imwrite(str(out / "overview.png"), grid[:, :, ::-1])
    with open(out / "poses.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(poses_rows[0]))
        w.writeheader()
        w.writerows(poses_rows)
    sym = {"feasible": "✓", "infeasible": "✗", "unknown": "?", "n/a": "–", "not checked": "·"}
    with open(out / "feasibility.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "instruction", *LAYS])
        for t in tasks:
            w.writerow([t, feas["L00"][t]["instruction"], *[feas[l][t]["status"] for l in LAYS]])
    pro = pro_mapping()
    with open(out / "pro_swap_mapping.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pro[0]))
        w.writeheader()
        w.writerows(pro)
    write_index(out, lays, feas, tasks, sym, poses_rows, pro, root)
    print(f"[previews] {out / 'index.md'}")
    return 0


def write_index(out: Path, lays: dict[str, Any], feas: dict[str, Any], tasks: list[str], sym: dict[str, str],
                poses_rows: list[dict[str, Any]], pro: list[dict[str, str]], root: Path) -> None:  # fmt: skip
    L = ["# T044 layout previews (stage 1)", ""]
    L += [
        "16 LIBERO-Goal layouts: L00 original, P01–P09 = the 9 distinct LIBERO-PRO position swaps, N1–N6 = new.",
        "Images are the policy's view at init 0 (agentview | wrist, robot at the top; +y = image left).",
        "Sketch: ○ old position, ● new, arrow = move, shaded box = footprint at init 0, pink box = `front of the stove`"
        " goal region (dotted = where it was).",
        "",
        "![overview](overview.png)",
        "",
        "## Changes I made beyond the spec (please confirm)",
        "",
    ]
    adj = []
    for lid in LAYS:
        extra = [n for n in lays[lid]["notes"][1:]]
        if extra:
            adj.append(f"- **{lid}** ({lays[lid]['title']}): " + "; ".join(extra))
    L += adj + [""]
    L += [
        "- **P09 direction**: the request was ~5 cm to image *right* (−y). At the cheese spot the stove's footprint"
        " already overlaps the plate and the bowl by ~2 cm, and every −y shift up to 15 cm overlaps more, so the"
        " stove moved 5 cm to image **left** (+y), the smallest shift that clears everything (`fit.py`).",
        "- **P04 orientation**: a position-only swap leaves the cabinet's drawers facing the table edge. LIBERO-PRO's"
        " own file gives the cabinet the stove region's yaw (0), i.e. turned 180° with drawers to the scene centre;"
        " we do the same. PRO would also turn the stove 180° (knob to the camera side); we keep the stove's yaw.",
        "- **N5 / N6**: after the requested +5 cm toward the camera and the 180° turn, the cabinet / rack still"
        " overlapped the plate and the bowl, so they moved further to image left (+6 / +8 cm). They now cover the"
        " original `front of the stove` region (the stove did not move, so that goal region stays put).",
        "- **Goal region `front of the stove`** moves with the stove (same table-frame offset +36 cm in x) in P04,"
        " P09 and N4; in all three it lands on the camera side of the stove (x = +0.31 … +0.41).",
        "",
    ]
    L += ["## Feasibility (scripted policy on init 0–2; ✓ reached ≥ 1 / ✗ never / ? needs a primitive it lacks)", ""]
    L += ["| task | " + " | ".join(LAYS) + " |", "|---|" + "---|" * len(LAYS)]
    for t in tasks:
        L.append(f"| {t} | " + " | ".join(sym.get(feas[l][t]["status"], "·") for l in LAYS) + " |")
    L += ["", "Task sentences: `feasibility.csv`. Goals already true at t = 0: none in any kept init state "
          "(the sampler drops such states; no goal was true in every sample).", ""]  # fmt: skip
    for lid in LAYS:
        lay = lays[lid]
        L += [f"## {lid} — {lay['title']}", ""]
        L += [f"![{lid}](frames/{lid}_agentview_wrist.png) ![{lid} sketch](sketch/{lid}.png)", ""]
        if lay["region_edits"]:
            L += ["| region | center (x, y) | yaw |", "|---|---|---|"]
            for reg, e in lay["region_edits"].items():
                L.append(f"| {reg} | {e.get('xy', '')} | {round(math.degrees(e['yaw'])) if 'yaw' in e else ''} |")
            L.append("")
        rows = [r for r in poses_rows if r["layout"] == lid]
        L += ["| object | target | realized mean (10 inits) | max deviation cm | yaw ° |", "|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['object']} | ({r['target_x']:+.2f}, {r['target_y']:+.2f}) | ({r['real_x_mean']:+.3f}, "
                     f"{r['real_y_mean']:+.3f}) | {r['real_max_dev_cm']} | {r['yaw_deg']} |")  # fmt: skip
        if lid != "L00":
            meta = json.loads((root / "layouts" / lid / "layout.json").read_text())
            L += ["", f"Init states: 10 kept of {meta['n_scanned']} sampled (seeds {meta['seeds'][0]}…"
                  f"{meta['seeds'][-1]}); dropped: {len(meta['dropped'])}.", ""]  # fmt: skip
        else:
            L += ["", "Init states: the original init files 0–9 of each task (as the original runs).", ""]
        bad = [t for t in tasks if feas[lid][t]["status"] not in ("feasible",)]
        if bad:
            L.append("Not scripted-feasible: " + ", ".join(f"{t} ({feas[lid][t]['status']})" for t in bad))
            L.append("")
    L += ["## LIBERO-PRO position swaps: 38 entries → 9 swaps", "",
          f"Source: `{PRO_YAML}` (libero_goal). Full table: `pro_swap_mapping.csv`.", "",
          "| layout | swap | PRO entries (task: object) |", "|---|---|---|"]  # fmt: skip
    from layouts import PRO_SWAPS

    for lid, (a, b) in PRO_SWAPS.items():
        ents = [f"{r['task']}: {r['object']}" for r in pro if r["layout"] == lid]
        L.append(f"| {lid} | {a} ↔ {b} | {len(ents)}: " + "; ".join(ents) + " |")
    L.append(f"\nTotal {len(pro)} entries.")
    (out / "index.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
