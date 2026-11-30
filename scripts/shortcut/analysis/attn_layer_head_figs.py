"""T038 figures (CPU): per-layer × per-head action-expert attention for the 36 episodes of attn_layer_head.py.

Per episode, in <out>/<suite>/<task>/i<NN>_<outcome>/:
  1_mass_layer_head.png        7 heatmaps (input type): rows layer 0–17, cols head 0–7, share (mean over calls, steps)
  1b_mass_layer_head_phase.png same, split before grasp / grasp→release / after release
  2_mass_time.png              7 rows (input type) × 8 cols (head): layer × call heatmaps, grasp/release marked
  3_overlay_<cam>_c<NN>_<key>.jpg  18 × 8 overlay grid at 5 key calls, per camera
  4_overlay_<cam>.mp4          one frame per policy call (3 fps), same 18 × 8 grid
  failures also: 5_diff_vs_success.png, 5_side_<cam>_<j>_<key>.jpg (success | failure grids)
Across episodes: <out>/summary/*.png, <out>/index.csv.

  python attn_layer_head_figs.py --workers 8 [--only goal/G1]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import cv2
import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = Path("/outputs/VLA-shortcut-exps/experiments/libero_attn_layer_head")
TYPES = ["agentview", "wrist", "BOS", "instruction", "state", "template", "action"]
CAMS = ["agentview", "wrist"]
OBS_KEY = {"agentview": "image", "wrist": "image2"}
P = 16
NL, NH = 18, 8
TILE = 96
SEQ = "Blues"
DIV = "RdBu_r"
CMAP = plt.get_cmap("inferno")
JPG = [cv2.IMWRITE_JPEG_QUALITY, 90]
PHASES = ["before grasp", "grasp→release", "after release"]


def _int(x: str) -> int | None:
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------------------------------- events


def key_calls(r: dict[str, Any], C: int) -> list[tuple[int, str]]:  # noqa: N803
    """(call, label) for 5 key calls; falls back to quartiles when the episode has no grasp event."""
    g, rl = _int(r["grasp_call"]), _int(r["release_call"])
    if g is not None and rl is not None and rl > g:
        ks = [(0, "start"), (max(g - 1, 0), "pregrasp"), (g, "grasp"), ((g + rl) // 2, "carry"), (rl, "release")]
    elif g is not None:
        ks = [(0, "start"), (max(g - 1, 0), "pregrasp"), (g, "grasp"), (min(g + 3, C - 1), "carry"), (C - 1, "last")]
    else:
        ks = [(0, "start"), (C // 4, "q25"), (C // 2, "q50"), (3 * C // 4, "q75"), (C - 1, "last")]
    return [(min(max(c, 0), C - 1), k) for c, k in ks]


def phase_masks(r: dict[str, Any], C: int) -> tuple[list[np.ndarray], list[str], str]:  # noqa: N803
    g, rl = _int(r["grasp_call"]), _int(r["release_call"])
    c = np.arange(C)
    if g is not None:
        rl2 = rl if rl is not None and rl > g else C
        return [c < g, (c >= g) & (c < rl2), c >= rl2], PHASES, "events"
    th = [c < C // 3, (c >= C // 3) & (c < 2 * C // 3), c >= 2 * C // 3]
    return th, ["first third", "middle third", "last third"], "no grasp event: thirds of the episode"


# ------------------------------------------------------------------------------------------- loading


def load(r: dict[str, Any]) -> dict[str, Any]:
    z = np.load(r["cache_path"])
    with np.load(r["obs_path"]) as o:
        frames = {"agentview": o["image"], "wrist": o["image2"]}
    patch = z["patch"].astype(np.float32).mean(1)  # (C, 18, 8, 512) mean over the 10 denoising steps
    return {"mass": z["mass"].mean(1), "patch": patch, "frames": frames, "C": patch.shape[0]}


def title_of(r: dict[str, Any]) -> str:
    return f"{r['suite']} {r['task']} | init {int(r['init'])} | {r['outcome']} | \"{r['instruction']}\""


# ------------------------------------------------------------------------------------------- heatmaps


def _heat(ax: Any, m: np.ndarray, vmax: float, cmap: str, vmin: float = 0.0, annot: bool = True) -> Any:
    im = ax.imshow(m, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(NH), [f"H{h}" for h in range(NH)], fontsize=6)
    ax.set_yticks(range(NL), [f"L{i}" for i in range(NL)], fontsize=6)
    ax.tick_params(length=0)
    if annot:
        lim = max(abs(vmin), abs(vmax))
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m[i, j]
                dark = abs(v) > 0.6 * lim
                ax.text(j, i, f"{v * 100:.0f}" if abs(v) >= 0.005 else "", ha="center", va="center",
                        fontsize=4.5, color="white" if dark else "#333333")  # fmt: skip
    return im


def fig_mass(r: dict[str, Any], e: dict[str, Any], d: Path) -> None:
    m = e["mass"].mean(0)  # (18, 8, 7)
    fig, axs = plt.subplots(1, 7, figsize=(17, 5.6), constrained_layout=True)
    for k, ax in enumerate(axs):
        vmax = max(float(m[..., k].max()), 1e-3)
        im = _heat(ax, m[..., k], vmax, SEQ)
        ax.set_title(f"{TYPES[k]}\nmean {m[..., k].mean() * 100:.1f}%", fontsize=9)
        fig.colorbar(im, ax=ax, shrink=0.6, format=lambda x, _: f"{x * 100:.0f}%")
    fig.suptitle(title_of(r) + "\nshare of the 50 action queries' attention per input type (rows: expert layer, cols: head; "
                 "mean over calls and the 10 denoising steps; numbers = %, own colour scale per panel)", fontsize=9)
    fig.savefig(d / "1_mass_layer_head.png", dpi=130)
    plt.close(fig)
    masks, names, how = phase_masks(r, e["C"])
    fig, axs = plt.subplots(3, 7, figsize=(17, 15), constrained_layout=True)
    for k in range(7):
        ms = [e["mass"][mk].mean(0)[..., k] if mk.any() else np.full((NL, NH), np.nan) for mk in masks]
        vmax = max(float(np.nanmax(ms)), 1e-3)
        for p in range(3):
            ax = axs[p, k]
            im = _heat(ax, ms[p], vmax, SEQ)
            ax.set_title(f"{TYPES[k]} | {names[p]} (n={int(masks[p].sum())})", fontsize=8)
        fig.colorbar(im, ax=axs[:, k], shrink=0.3, format=lambda x, _: f"{x * 100:.0f}%")
    fig.suptitle(title_of(r) + f"\nshare per input type by phase ({how}; grasp={r['grasp_call'] or '-'}, "
                 f"release={r['release_call'] or '-'}); colour scale shared within a column", fontsize=9)
    fig.savefig(d / "1b_mass_layer_head_phase.png", dpi=110)
    plt.close(fig)


def fig_time(r: dict[str, Any], e: dict[str, Any], d: Path) -> None:
    m = e["mass"]  # (C, 18, 8, 7)
    C = e["C"]  # noqa: N806
    g, rl = _int(r["grasp_call"]), _int(r["release_call"])
    fig, axs = plt.subplots(7, 8, figsize=(20, 20), sharex=True, sharey=True, constrained_layout=True)
    for k in range(7):
        vmax = max(float(np.percentile(m[..., k], 99.5)), 1e-3)
        for h in range(8):
            ax = axs[k, h]
            im = ax.imshow(m[:, :, h, k].T, cmap=SEQ, vmin=0, vmax=vmax, aspect="auto", interpolation="nearest",
                           origin="upper")  # fmt: skip
            for c, ls in ((g, "-"), (rl, "--")):
                if c is not None:
                    ax.axvline(c, color="#d62728", lw=1.0, ls=ls)
            if k == 0:
                ax.set_title(f"head {h}", fontsize=10)
            if h == 0:
                ax.set_ylabel(f"{TYPES[k]}\nlayer", fontsize=9)
            if k == 6:
                ax.set_xlabel("policy call", fontsize=8)
            ax.set_yticks([0, 5, 11, 17])
            ax.tick_params(labelsize=7)
        fig.colorbar(im, ax=axs[k, :], shrink=0.8, pad=0.01, format=lambda x, _: f"{x * 100:.0f}%")
    fig.suptitle(title_of(r) + f"\nshare per input type over time: each panel = layer (rows) × policy call (cols), {C} calls; "
                 "red solid = grasp, red dashed = release; colour scale shared within a row (99.5th pct)", fontsize=10)
    fig.savefig(d / "2_mass_time.png", dpi=90)
    plt.close(fig)


# ------------------------------------------------------------------------------------------- overlays


def overlay(img: np.ndarray, m: np.ndarray, q: float = 97) -> np.ndarray:
    """cand31 overlay: heat scaled to the tile's q-th percentile patch, alpha follows the value."""
    v = np.clip(m / max(np.percentile(m, q), 1e-12), 0, 1)
    v = cv2.resize(v, img.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    rgb = CMAP(v)[..., :3] * 255
    a = (0.15 + 0.7 * v)[..., None]
    return (img * (1 - a) + rgb * a).astype(np.uint8)


def _txt(img: np.ndarray, s: str, xy: tuple[int, int], scale: float = 0.4, color=(255, 255, 255), th: int = 1) -> None:
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def grid(e: dict[str, Any], call: int, cam: str, head_lines: list[str]) -> np.ndarray:
    """18 × 8 grid of overlays (layer rows × head cols) + header with the frame and text."""
    c = CAMS.index(cam)
    img = cv2.resize(e["frames"][cam][call], (TILE, TILE), interpolation=cv2.INTER_AREA)
    LM, TM, HH = 40, 18, 118  # noqa: N806  (808 × 1864: multiples of 8 for h264)
    W, H = LM + NH * TILE, HH + TM + NL * TILE  # noqa: N806
    out = np.full((H, W, 3), 20, np.uint8)
    pm = e["patch"][call, :, :, c * P * P : (c + 1) * P * P]  # (18, 8, 256)
    for li in range(NL):
        for h in range(NH):
            m = pm[li, h].reshape(P, P)
            t = overlay(img, m)
            share = float(m.sum()) * 100
            cv2.rectangle(t, (0, 0), (40, 13), (0, 0, 0), -1)
            _txt(t, f"{share:.1f}%" if share < 10 else f"{share:.0f}%", (2, 10), 0.33)
            y, x = HH + TM + li * TILE, LM + h * TILE
            out[y : y + TILE, x : x + TILE] = t
            out[y : y + TILE, x + TILE - 1] = 20
            out[y + TILE - 1, x : x + TILE] = 20
    for li in range(NL):
        _txt(out, f"L{li}", (4, HH + TM + li * TILE + TILE // 2 + 4), 0.4)
    for h in range(NH):
        _txt(out, f"H{h}", (LM + h * TILE + TILE // 2 - 8, HH + TM - 4), 0.4)
    big = cv2.resize(e["frames"][cam][call], (HH - 8, HH - 8), interpolation=cv2.INTER_AREA)
    out[4 : HH - 4, W - HH + 4 : W - 4] = big
    for i, s in enumerate(head_lines):
        _txt(out, s, (6, 18 + 18 * i), 0.42)
    return out


def head_lines(r: dict[str, Any], cam: str, call: int, C: int, key: str = "") -> list[str]:  # noqa: N803
    ins = r["instruction"]
    lines = [f"{r['suite']} {r['task']} | init {int(r['init'])} | {r['outcome']}",
             (ins[:62] + "...") if len(ins) > 65 else ins,
             f"{cam} | call {call}/{C - 1} (env step {call * 10}) {key}",
             f"grasp {r['grasp_call'] or '-'} release {r['release_call'] or '-'}",
             "tile: 1 head; % = its share on this camera", ]  # fmt: skip
    return lines


def write_video(frames: list[np.ndarray], path: Path) -> None:
    w = imageio.get_writer(path, fps=3, codec="libx264", pixelformat="yuv420p", quality=None, macro_block_size=8,
                           output_params=["-crf", "28", "-preset", "medium", "-movflags", "+faststart"])  # fmt: skip
    for f in frames:
        w.append_data(f)
    w.close()


def fig_overlays(r: dict[str, Any], e: dict[str, Any], d: Path) -> list[str]:
    C = e["C"]  # noqa: N806
    keys = key_calls(r, C)
    for cam in CAMS:
        for call, key in keys:
            p = d / f"3_overlay_{cam}_c{call:02d}_{key}.jpg"
            cv2.imwrite(str(p), cv2.cvtColor(grid(e, call, cam, head_lines(r, cam, call, C, f"[{key}]")), cv2.COLOR_RGB2BGR), JPG)
        vp = d / f"4_overlay_{cam}.mp4"
        lab = {c: k for c, k in keys}
        write_video([grid(e, c, cam, head_lines(r, cam, c, C, f"[{lab[c]}]" if c in lab else "")) for c in range(C)], vp)
    return [f"{c}:{k}" for c, k in keys]


# ------------------------------------------------------------------------------------------- success vs failure


def fig_fail(r: dict[str, Any], e: dict[str, Any], rs: dict[str, Any], es: dict[str, Any], d: Path) -> None:
    n0 = min(5, e["C"], es["C"])
    rows = [("all calls", e["mass"].mean(0) - es["mass"].mean(0)),
            (f"calls 0–{n0 - 1}", e["mass"][:n0].mean(0) - es["mass"][:n0].mean(0))]  # fmt: skip
    fig, axs = plt.subplots(2, 7, figsize=(17, 10.5), constrained_layout=True)
    for k in range(7):
        lim = max(float(max(np.abs(x[..., k]).max() for _, x in rows)), 1e-3)
        for i, (name, x) in enumerate(rows):
            im = _heat(axs[i, k], x[..., k], lim, DIV, vmin=-lim)
            axs[i, k].set_title(f"{TYPES[k]} | {name}", fontsize=8)
        fig.colorbar(im, ax=axs[:, k], shrink=0.4, format=lambda x, _: f"{x * 100:+.0f}")
    fig.suptitle(f"{r['suite']} {r['task']}: failure init {int(r['init'])} − success init {int(rs['init'])} "
                 f"(share in percentage points; red = more in the failure)\n\"{r['instruction']}\"; "
                 f"row 2 = first {n0} calls only (before the trials diverge much)", fontsize=9)
    fig.savefig(d / "5_diff_vs_success.png", dpi=120)
    plt.close(fig)
    kf, ks = key_calls(r, e["C"]), key_calls(rs, es["C"])
    fail_has = _int(r["grasp_call"]) is not None
    for j, (cs, key) in enumerate(ks):
        cf = kf[j][0] if fail_has else min(cs, e["C"] - 1)
        how = "own events" if fail_has else "same call index"
        for cam in CAMS:
            a = grid(es, cs, cam, head_lines(rs, cam, cs, es["C"], f"[{key}]"))
            b = grid(e, cf, cam, head_lines(r, cam, cf, e["C"], f"[{kf[j][1] if fail_has else key}, {how}]"))
            gap = np.full((a.shape[0], 16, 3), 255, np.uint8)
            cv2.imwrite(str(d / f"5_side_{cam}_{j}_{key}.jpg"), cv2.cvtColor(np.concatenate([a, gap, b], 1), cv2.COLOR_RGB2BGR), JPG)


# ------------------------------------------------------------------------------------------- driver


def do_episode(args: tuple[dict[str, Any], dict[str, Any] | None, Path, bool]) -> dict[str, Any]:
    r, rs, out, video = args
    d = out / r["dir"]
    d.mkdir(parents=True, exist_ok=True)
    e = load(r)
    fig_mass(r, e, d)
    fig_time(r, e, d)
    keys = fig_overlays(r, e, d) if video else []
    if rs is not None:
        fig_fail(r, e, rs, load(rs), d)
    return {"dir": r["dir"], "key_calls": ";".join(keys)}


def summary(rows: list[dict[str, Any]], out: Path) -> dict[str, Any]:
    s = out / "summary"
    s.mkdir(exist_ok=True)
    M = {r["dir"]: np.load(r["cache_path"])["mass"].mean((0, 1)) for r in rows}  # noqa: N806
    groups = {"all 36": rows, **{su: [r for r in rows if r["suite"] == su] for su in ("goal", "spatial", "object")}}
    fig, axs = plt.subplots(4, 7, figsize=(17, 20), constrained_layout=True)
    for k in range(7):
        ms = [np.mean([M[r["dir"]] for r in g], 0)[..., k] for g in groups.values()]
        vmax = max(float(np.max(ms)), 1e-3)
        for i, (gname, g) in enumerate(groups.items()):
            im = _heat(axs[i, k], ms[i], vmax, SEQ)
            axs[i, k].set_title(f"{TYPES[k]} | {gname} (n={len(g)})", fontsize=8)
        fig.colorbar(im, ax=axs[:, k], shrink=0.3, format=lambda x, _: f"{x * 100:.0f}%")
    fig.suptitle("share per input type, layer × head, mean over episodes (each episode = mean over calls and steps)", fontsize=10)
    fig.savefig(s / "mass_layer_head_mean.png", dpi=110)
    plt.close(fig)
    # consistency across episodes: per-episode std of each cell
    allm = np.stack([M[r["dir"]] for r in rows])
    fig, axs = plt.subplots(1, 7, figsize=(17, 5.6), constrained_layout=True)
    for k in range(7):
        im = _heat(axs[k], allm[..., k].std(0), max(float(allm[..., k].std(0).max()), 1e-4), "Greys")
        axs[k].set_title(f"{TYPES[k]}: std over 36 ep", fontsize=8)
        fig.colorbar(im, ax=axs[k], shrink=0.6, format=lambda x, _: f"{x * 100:.1f}")
    fig.suptitle("between-episode std of the layer × head share (percentage points)", fontsize=10)
    fig.savefig(s / "mass_layer_head_std.png", dpi=110)
    plt.close(fig)
    # failure − success, all 6 pairs
    fails = [r for r in rows if r["outcome"] == "fail"]
    succ = {(r["suite"], r["task"]): r for r in rows if r["outcome"] == "success"}
    fig, axs = plt.subplots(len(fails), 7, figsize=(17, 4.6 * len(fails)), constrained_layout=True)
    diffs = []
    for i, r in enumerate(fails):
        x = M[r["dir"]] - M[succ[r["suite"], r["task"]]["dir"]]
        diffs.append(x)
        for k in range(7):
            lim = max(float(np.abs(x[..., k]).max()), 1e-3)
            im = _heat(axs[i, k], x[..., k], lim, DIV, vmin=-lim)
            axs[i, k].set_title(f"{r['task']} i{int(r['init'])} | {TYPES[k]}", fontsize=8)
            fig.colorbar(im, ax=axs[i, k], shrink=0.6, format=lambda v, _: f"{v * 100:+.0f}")
    fig.suptitle("failure − success (same task), mean over calls; percentage points; red = more in the failure", fontsize=10)
    fig.savefig(s / "fail_minus_success_all.png", dpi=90)
    plt.close(fig)
    # head specialisation: per layer, which head carries the most of each camera / instruction
    stats: dict[str, Any] = {}
    mean = allm.mean(0)
    for k in range(7):
        flat = mean[..., k]
        top = np.dstack(np.unravel_index(np.argsort(-flat.ravel())[:5], flat.shape))[0]
        stats[TYPES[k]] = {"mean_share": round(float(flat.mean()), 4),
                           "top5_layer_head": [[int(a), int(b), round(float(flat[a, b]), 4)] for a, b in top],
                           "between_head_cv_by_layer": [round(float(flat[li].std() / max(flat[li].mean(), 1e-9)), 3) for li in range(NL)]}  # fmt: skip
    dd = np.stack(diffs)
    stats["fail_minus_success"] = {
        TYPES[k]: {"mean_over_pairs_top5": [[int(a), int(b), round(float(dd.mean(0)[a, b, k]), 4)] for a, b in
                   np.dstack(np.unravel_index(np.argsort(-np.abs(dd.mean(0)[..., k]).ravel())[:5], (NL, NH)))[0]],
                   "same_sign_pairs_max": int(max(np.abs(np.sign(dd[..., k]).sum(0)).max(), 0))}
        for k in range(7)
    }  # fmt: skip
    (s / "stats.json").write_text(json.dumps(stats, indent=1))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default=None)
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    with open(out / "episodes.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    succ = {(r["suite"], r["task"]): r for r in rows if r["outcome"] == "success"}
    jobs = [(r, succ[r["suite"], r["task"]] if r["outcome"] == "fail" else None, out, not a.no_video) for r in rows
            if not a.only or any(s in r["dir"] for s in a.only.split(","))]  # fmt: skip
    with Pool(min(a.workers, 8)) as pool:
        res = {x["dir"]: x for x in pool.imap_unordered(do_episode, jobs)}
        for x in res.values():
            print("[figs]", x["dir"], x["key_calls"], flush=True)
    if a.only:
        return
    summary(rows, out)
    checks = {p["dir"]: p for p in json.loads((out / "checks.json").read_text())["per_episode"]} if (out / "checks.json").exists() else {}
    cols = ["suite", "task", "init", "outcome", "instruction", "n_calls", "grasp_call", "release_call", "key_calls",
            "dir", "files", "act_max_diff_recorded", "r_attn_img_rich", "r_attn_head_rich", "r_attn_img_old",
            "r_attn_head_old", "cache_path"]  # fmt: skip
    with open(out / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in rows:
            d = out / r["dir"]
            c = checks.get(r["dir"], {})
            w.writerow({**{k: r[k] for k in cols if k in r}, "key_calls": res[r["dir"]]["key_calls"],
                        "files": ";".join(sorted(p.name for p in d.iterdir())),
                        **{k: (round(c[k], 6) if k in c else "") for k in cols[11:16]}})  # fmt: skip


if __name__ == "__main__":
    main()
