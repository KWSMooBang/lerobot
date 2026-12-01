"""T039 figures (CPU): VLM instruction-token → image-patch attention per layer × head for the 36 T038 episodes.

Per episode, in <out>/<suite>/<task>/i<NN>_<outcome>/:
  1_mass_token_layer_head.png    per instruction token (row): layer × head share to agentview / wrist / BOS
                                 (mean over calls)
  1b_mass_token_layer.png        token × layer (head mean): image (both cameras), agentview, wrist, BOS, instruction,
                                 state + template
  2_tokenlayer_<cam>_cNN_<key>.jpg   rows = layer 0–17, cols = instruction tokens; tile = head-mean attention of the
                                 token on that camera (own colour scale per tile, % = the token's share on the camera)
  3_tok<j>_<word>_<cam>_cNN_<key>.jpg  18 × 8 (layer × head) grid for one token; content tokens at the 5 key calls,
                                 other tokens at call 0 only
  4_tokenlayer_<cam>.mp4         figure 2 over calls (one frame per policy call, 3 fps)
  failures also: 5_diff_vs_success.png (image share, failure − success, token × layer × head),
                 5_side_<cam>_<j>_<key>.jpg (figure 2, success | failure at matched phases)
Across episodes: <out>/summary/ (layer × head maps, object-mask check, fail − success, stats.json), <out>/index.csv.

  python vlm_instr_patch_figs.py --workers 8 [--only goal/G2] [--no-video] [--summary-only]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from attn_layer_head_figs import _heat, _int, key_calls, overlay, write_video  # noqa: E402

OUT = Path("/outputs/VLA-shortcut-exps/experiments/libero_vlm_instr_patch")
OBJMASK = Path("/data0/woosung/datasets/VLA-shortcut-exps/cache/t039_vlm_instr_patch/objmask")
KT = ["agentview", "wrist", "BOS", "instruction", "state", "template"]
CAMS = ["agentview", "wrist"]
P = 16
NL, NH = 18, 8
TILE = 96
SEQ, DIV = "Blues", "RdBu_r"
JPG = [cv2.IMWRITE_JPEG_QUALITY, 85]
STOP = {"the", "a", "an", "of", "on", "in", "it", "and", "to", "into", "at", "up", "top", "next", "inside", "between",
        "from", "with", "back", "front", "left", "right", "",}  # fmt: skip
VERBS = {"put", "place", "pick", "open", "close", "turn", "push", "stack"}


# ------------------------------------------------------------------------------------------- tokens


def clean(t: str) -> str:
    return t.replace("▁", "").strip()


def words_of(toks: list[str]) -> tuple[list[str], list[int]]:
    """Whole words from sentencepiece tokens (▁ starts a word) and the word index of each token."""
    words: list[str] = []
    widx = []
    for t in toks:
        if t.startswith("▁") or not words:
            words.append(clean(t).lower())
        else:
            words[-1] += clean(t).lower()
        widx.append(len(words) - 1)
    return words, widx


def token_kind(word: str) -> str:
    if word in VERBS:
        return "verb"
    if word in STOP or len(word) < 3:
        return "other"
    return "noun"


def label(toks: list[str]) -> list[str]:
    return [clean(t) or "_" for t in toks]


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "", s) or "tok"


# ------------------------------------------------------------------------------------------- object masks


def _parts(name: str) -> list[str]:
    base = name.split(":")[0]
    return [p for p in base.split("_") if not p.isdigit()]


def word_objects(words: list[str], names: list[str], goal: list[list[str]]) -> list[list[int]]:
    """Per word: indices of the mask objects it names (empty = not an object word).

    Match: the word equals a part of the object name (plural-insensitive); a neighbouring word that also matches
    narrows the set (bbq sauce vs tomato sauce); 'drawer' → the cabinet drawer named by top/middle/bottom before it
    (else all drawers); several instances left (two black bowls) → the one in the task goal if it is among them."""
    objs = [i for i, n in enumerate(names) if n not in ("robot", "table") and ":" not in n]
    goal_objs = {a for g in goal for a in g[1:]}
    cand: list[set[int]] = []
    for w in words:
        s: set[int] = set()
        if token_kind(w) == "noun":
            if w in ("drawer", "drawers"):
                s = {i for i, n in enumerate(names) if ":cabinet_" in n}
            else:
                s = {i for i in objs if any(p == w or p.rstrip("s") == w.rstrip("s") for p in _parts(names[i]))}
        cand.append(s)
    out = []
    for k, s in enumerate(cand):
        if s:
            for j in (k - 1, k + 1):
                if 0 <= j < len(cand) and cand[j] and (s & cand[j]) and (s & cand[j]) != s:
                    s = s & cand[j]
            if words[k].startswith("drawer") and k > 0 and words[k - 1] in ("top", "middle", "bottom"):
                s = {i for i in s if names[i].endswith(f"cabinet_{words[k - 1]}")} or s
            if len(s) > 1:
                g = {i for i in s if names[i] in goal_objs or any(names[i] == a.rsplit("_", 1)[0] for a in goal_objs)}
                s = g or s
        out.append(sorted(s))
    return out


# ------------------------------------------------------------------------------------------- loading


def load(r: dict[str, Any], frames: bool = True) -> dict[str, Any]:
    z = np.load(r["cache_path"])
    toks = [str(t) for t in z["instr_tok"]]
    e: dict[str, Any] = {"i2p": z["i2p"], "mass": z["mass"], "toks": toks, "labels": label(toks), "C": z["i2p"].shape[0]}
    e["words"], e["widx"] = words_of(toks)
    e["kind"] = [token_kind(e["words"][w]) for w in e["widx"]]
    if frames:
        with np.load(r["obs_path"]) as o:
            e["frames"] = {"agentview": o["image"], "wrist": o["image2"]}
    return e


def title_of(r: dict[str, Any]) -> str:
    return f"{r['suite']} {r['task']} | init {int(r['init'])} | {r['outcome']} | \"{r['instruction']}\""


# ------------------------------------------------------------------------------------------- 1: key-type mass


def fig_mass(r: dict[str, Any], e: dict[str, Any], d: Path) -> None:
    m = e["mass"].mean(0)  # (18, 8, n, 6)
    n = m.shape[2]
    cols = [(0, "agentview"), (1, "wrist"), (2, "BOS")]
    fig, axs = plt.subplots(n, 3, figsize=(8.4, 3.3 * n), constrained_layout=True, squeeze=False)
    vmax = {k: max(float(m[..., k].max()), 1e-3) for k, _ in cols}
    for j in range(n):
        for c, (k, name) in enumerate(cols):
            ax = axs[j, c]
            im = _heat(ax, m[:, :, j, k], vmax[k], SEQ)
            ax.set_title(f"\"{e['labels'][j]}\" ({e['kind'][j]}) → {name}  mean {m[:, :, j, k].mean() * 100:.1f}%", fontsize=8)
            if j == n - 1:
                fig.colorbar(im, ax=axs[:, c], shrink=0.15, location="bottom", format=lambda x, _: f"{x * 100:.0f}%")
    fig.suptitle(title_of(r) + "\nVLM: share of each instruction token's attention going to agentview / wrist / BOS "
                 "(rows: VLM layer, cols: head; mean over calls; numbers = %; colour scale shared within a column)", fontsize=8)
    fig.savefig(d / "1_mass_token_layer_head.png", dpi=100)
    plt.close(fig)
    # token × layer summary (head mean)
    hm = m.mean(1)  # (18, n, 6)
    panels = [("image (agentview + wrist)", hm[..., 0] + hm[..., 1]), ("agentview", hm[..., 0]), ("wrist", hm[..., 1]),
              ("BOS", hm[..., 2]), ("instruction", hm[..., 3]), ("state + template", hm[..., 4] + hm[..., 5])]  # fmt: skip
    fig, axs = plt.subplots(1, 6, figsize=(4 + 2.1 * 6 + 0.25 * n, 0.32 * n + 3.2), constrained_layout=True)
    for ax, (name, x) in zip(axs, panels, strict=True):
        im = ax.imshow(x.T, cmap=SEQ, vmin=0, vmax=max(float(x.max()), 1e-3), aspect="auto", interpolation="nearest")
        for a in range(n):
            for li in range(NL):
                v = x[li, a]
                ax.text(li, a, f"{v * 100:.0f}", ha="center", va="center", fontsize=4.5,
                        color="white" if v > 0.6 * x.max() else "#333333")  # fmt: skip
        ax.set_xticks(range(NL), [str(i) for i in range(NL)], fontsize=6)
        ax.set_yticks(range(n), [f"{e['labels'][a]}" for a in range(n)], fontsize=7)
        ax.set_xlabel("VLM layer", fontsize=7)
        ax.set_title(f"{name}\nmean {x.mean() * 100:.1f}%", fontsize=8)
        fig.colorbar(im, ax=ax, shrink=0.6, format=lambda v, _: f"{v * 100:.0f}%")
    fig.suptitle(title_of(r) + "\ntoken × layer share by key type (head mean, mean over calls; numbers = %)", fontsize=8)
    fig.savefig(d / "1b_mass_token_layer.png", dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------------------------------- overlays


def _txt(img: np.ndarray, s: str, xy: tuple[int, int], scale: float = 0.4, color=(255, 255, 255), th: int = 1) -> None:
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def _tile(img: np.ndarray, m: np.ndarray) -> np.ndarray:
    t = overlay(img, m)
    share = float(m.sum()) * 100
    cv2.rectangle(t, (0, 0), (40, 13), (0, 0, 0), -1)
    _txt(t, f"{share:.1f}%" if share < 10 else f"{share:.0f}%", (2, 10), 0.33)
    return t


def _canvas(ncol: int, lines: list[str], frame: np.ndarray, col_labels: list[str]) -> tuple[np.ndarray, int, int]:
    LM, TM, HH = 40, 30, 118  # noqa: N806
    W = LM + ncol * TILE  # noqa: N806
    W = max(W, 560)  # noqa: N806  header text + frame need room
    W += (-W) % 8  # noqa: N806  h264 macro blocks
    H = HH + TM + NL * TILE  # noqa: N806
    H += (-H) % 8  # noqa: N806
    out = np.full((H, W, 3), 20, np.uint8)
    for li in range(NL):
        _txt(out, f"L{li}", (4, HH + TM + li * TILE + TILE // 2 + 4), 0.4)
    for j, s in enumerate(col_labels):
        x = LM + j * TILE
        _txt(out, s[:11], (x + 3, HH + TM - 8), 0.4 if len(s) <= 8 else 0.33)
    big = cv2.resize(frame, (HH - 8, HH - 8), interpolation=cv2.INTER_AREA)
    out[4 : HH - 4, W - HH + 4 : W - 4] = big
    for i, s in enumerate(lines):
        _txt(out, s, (6, 18 + 18 * i), 0.42)
    return out, LM, HH + TM


def grid_tokens(e: dict[str, Any], call: int, cam: str, lines: list[str]) -> np.ndarray:
    """rows = layer, cols = instruction token; tile = head-mean attention on the camera."""
    c = CAMS.index(cam)
    img = cv2.resize(e["frames"][cam][call], (TILE, TILE), interpolation=cv2.INTER_AREA)
    pm = e["i2p"][call, :, :, :, c * 256 : (c + 1) * 256].astype(np.float32).mean(1)  # (18, n, 256)
    n = pm.shape[1]
    out, x0, y0 = _canvas(n, lines, e["frames"][cam][call], e["labels"])
    for li in range(NL):
        for j in range(n):
            t = _tile(img, pm[li, j].reshape(P, P))
            y, x = y0 + li * TILE, x0 + j * TILE
            out[y : y + TILE, x : x + TILE] = t
            out[y : y + TILE, x + TILE - 1] = 20
            out[y + TILE - 1, x : x + TILE] = 20
    return out


def grid_heads(e: dict[str, Any], call: int, cam: str, j: int, lines: list[str]) -> np.ndarray:
    """T038 layout for one token: rows = layer, cols = head."""
    c = CAMS.index(cam)
    img = cv2.resize(e["frames"][cam][call], (TILE, TILE), interpolation=cv2.INTER_AREA)
    pm = e["i2p"][call, :, :, j, c * 256 : (c + 1) * 256].astype(np.float32)  # (18, 8, 256)
    out, x0, y0 = _canvas(NH, lines, e["frames"][cam][call], [f"H{h}" for h in range(NH)])
    for li in range(NL):
        for h in range(NH):
            t = _tile(img, pm[li, h].reshape(P, P))
            y, x = y0 + li * TILE, x0 + h * TILE
            out[y : y + TILE, x : x + TILE] = t
            out[y : y + TILE, x + TILE - 1] = 20
            out[y + TILE - 1, x : x + TILE] = 20
    return out


def lines_of(r: dict[str, Any], cam: str, call: int, C: int, key: str, what: str) -> list[str]:  # noqa: N803
    ins = r["instruction"]
    return [f"{r['suite']} {r['task']} | init {int(r['init'])} | {r['outcome']} | VLM",
            (ins[:62] + "...") if len(ins) > 65 else ins,
            f"{cam} | call {call}/{C - 1} (env step {call * 10}) {key}",
            f"grasp {r['grasp_call'] or '-'} release {r['release_call'] or '-'}",
            what]  # fmt: skip


def _jpg(p: Path, img: np.ndarray) -> None:
    cv2.imwrite(str(p), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), JPG)


def fig_overlays(r: dict[str, Any], e: dict[str, Any], d: Path, video: bool) -> list[str]:
    C = e["C"]  # noqa: N806
    keys = key_calls(r, C)
    lab = {c: k for c, k in keys}
    what2 = "col = token, tile = head mean; % = token's share on this camera"
    for cam in CAMS:
        for call, key in keys:
            _jpg(d / f"2_tokenlayer_{cam}_c{call:02d}_{key}.jpg", grid_tokens(e, call, cam, lines_of(r, cam, call, C, f"[{key}]", what2)))
        for j, (lab_j, kind) in enumerate(zip(e["labels"], e["kind"], strict=True)):
            calls = keys if kind != "other" else [(0, "start")]
            for call, key in calls:
                what3 = f"token {j} \"{lab_j}\" ({kind}); tile = 1 head; % = share on cam"
                _jpg(d / f"3_tok{j:02d}_{safe(lab_j)}_{cam}_c{call:02d}_{key}.jpg",
                     grid_heads(e, call, cam, j, lines_of(r, cam, call, C, f"[{key}]", what3)))  # fmt: skip
        if video:
            write_video([grid_tokens(e, c, cam, lines_of(r, cam, c, C, f"[{lab[c]}]" if c in lab else "", what2))
                         for c in range(C)], d / f"4_tokenlayer_{cam}.mp4")  # fmt: skip
    return [f"{c}:{k}" for c, k in keys]


# ------------------------------------------------------------------------------------------- 5: failure vs success


def fig_fail(r: dict[str, Any], e: dict[str, Any], rs: dict[str, Any], es: dict[str, Any], d: Path) -> None:
    if e["toks"] != es["toks"]:
        raise RuntimeError(f"{r['dir']}: tokens differ from the success episode")
    n = len(e["toks"])
    n0 = min(5, e["C"], es["C"])
    img = lambda x: x[..., 0] + x[..., 1]  # noqa: E731
    cols = [("agentview, all calls", e["mass"].mean(0)[..., 0] - es["mass"].mean(0)[..., 0]),
            ("wrist, all calls", e["mass"].mean(0)[..., 1] - es["mass"].mean(0)[..., 1]),
            (f"image, calls 0–{n0 - 1}", img(e["mass"][:n0].mean(0)) - img(es["mass"][:n0].mean(0)))]  # fmt: skip
    fig, axs = plt.subplots(n, 3, figsize=(8.4, 3.3 * n), constrained_layout=True, squeeze=False)
    for c, (name, x) in enumerate(cols):
        lim = max(float(np.abs(x).max()), 1e-3)
        for j in range(n):
            im = _heat(axs[j, c], x[:, :, j], lim, DIV, vmin=-lim)
            axs[j, c].set_title(f"\"{e['labels'][j]}\" | {name}", fontsize=8)
        fig.colorbar(im, ax=axs[:, c], shrink=0.15, location="bottom", format=lambda v, _: f"{v * 100:+.0f}")
    fig.suptitle(f"{r['suite']} {r['task']}: failure init {int(r['init'])} − success init {int(rs['init'])}, VLM "
                 f"instruction token → camera share (percentage points; red = more in the failure)\n\"{r['instruction']}\"; "
                 f"col 3 = both cameras, first {n0} calls only (before the trials diverge much); scale shared per column",
                 fontsize=8)  # fmt: skip
    fig.savefig(d / "5_diff_vs_success.png", dpi=100)
    plt.close(fig)
    kf, ks = key_calls(r, e["C"]), key_calls(rs, es["C"])
    fail_has = _int(r["grasp_call"]) is not None
    what = "col = token, tile = head mean; % = share on cam"
    for j, (cs, key) in enumerate(ks):
        cf = kf[j][0] if fail_has else min(cs, e["C"] - 1)
        how = "own events" if fail_has else "same call index"
        for cam in CAMS:
            a = grid_tokens(es, cs, cam, lines_of(rs, cam, cs, es["C"], f"[{key}]", what))
            b = grid_tokens(e, cf, cam, lines_of(r, cam, cf, e["C"], f"[{kf[j][1] if fail_has else key}, {how}]", what))
            gap = np.full((a.shape[0], 16, 3), 255, np.uint8)
            _jpg(d / f"5_side_{cam}_{j}_{key}.jpg", np.concatenate([a, gap, b], 1))


# ------------------------------------------------------------------------------------------- driver


def do_episode(args: tuple[dict[str, Any], dict[str, Any] | None, Path, bool]) -> dict[str, Any]:
    r, rs, out, video = args
    d = out / r["dir"]
    d.mkdir(parents=True, exist_ok=True)
    e = load(r)
    fig_mass(r, e, d)
    keys = fig_overlays(r, e, d, video)
    if rs is not None:
        fig_fail(r, e, rs, load(rs), d)
    return {"dir": r["dir"], "key_calls": ";".join(keys)}


# ------------------------------------------------------------------------------------------- summary


def objmask_of(r: dict[str, Any]) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    z = np.load(OBJMASK / f"{r['suite']}_{r['task']}_i{int(r['init']):02d}.npz")
    return z["masks"], [str(n) for n in z["names"]], json.loads(str(z["meta"]))


def grounding(r: dict[str, Any], e: dict[str, Any]) -> list[dict[str, Any]]:
    """Call 0: per object word token, on-object share of its camera attention vs the object's area (lift), per
    layer × head; control = the function tokens (the, on, ...) of the same sentence on the same mask."""
    masks, names, meta = objmask_of(r)
    wobj = word_objects(e["words"], names, meta["goal"])
    a = e["i2p"][0].astype(np.float32)  # (18, 8, n, 512)
    func = [j for j, k in enumerate(e["kind"]) if k == "other"]
    res = []
    for j, w in enumerate(e["widx"]):
        objs = wobj[w]
        if not objs:
            continue
        for ci, cam in enumerate(CAMS):
            mk = np.clip(masks[objs, ci].sum(0), 0, 1)  # (256,) patch coverage
            area = float(mk.mean())
            if area < 1 / 256:  # < one patch of the object visible in this camera
                continue
            ac = a[..., ci * 256 : (ci + 1) * 256]  # (18, 8, n, 256)
            tot = ac.sum(-1)
            on = (ac * mk).sum(-1) / np.maximum(tot, 1e-12)  # (18, 8, n) on-object share of the camera attention
            others = sorted({o for ww, ob in enumerate(wobj) for o in ob if ob and not set(ob) & set(objs)
                             and not any(names[o].split(":")[0] == names[q].split(":")[0] for q in objs)})
            oth = np.full((NL, NH), np.nan)
            if others:
                mo = np.clip(masks[others, ci].sum(0), 0, 1)
                if mo.mean() >= 1 / 256:
                    oth = ((ac[:, :, j] * mo).sum(-1) / np.maximum(tot[:, :, j], 1e-12)) / float(mo.mean())
            res.append({"dir": r["dir"], "token": e["labels"][j], "j": j, "word": e["words"][w], "cam": cam,
                        "other": oth, "other_objects": [names[i] for i in others],
                        "objects": [names[i] for i in objs], "area": area, "own": on[:, :, j] / area,
                        "func": on[:, :, func].mean(-1) / area if func else np.full((NL, NH), np.nan),
                        "cam_share": tot[:, :, j]})  # fmt: skip
    return res


def summary(rows: list[dict[str, Any]], out: Path) -> dict[str, Any]:
    s = out / "summary"
    s.mkdir(exist_ok=True)
    E = {r["dir"]: load(r, frames=False) for r in rows}  # noqa: N806
    M = {k: v["mass"].mean(0) for k, v in E.items()}  # (18, 8, n, 6) per episode  # noqa: N806
    stats: dict[str, Any] = {}
    # (a) layer × head share by key type: mean over tokens then episodes; by token kind and suite
    groups = {"all 36 ep, all tokens": [(r, None) for r in rows],
              "noun tokens": [(r, "noun") for r in rows], "verb tokens": [(r, "verb") for r in rows],
              "other tokens (the, on, ...)": [(r, "other") for r in rows],
              **{f"{su} (all tokens)": [(r, None) for r in rows if r["suite"] == su] for su in ("goal", "spatial", "object")}}  # fmt: skip

    def gmean(g: list[tuple[dict[str, Any], str | None]]) -> np.ndarray:
        xs = []
        for r, kind in g:
            sel = [j for j, k in enumerate(E[r["dir"]]["kind"]) if kind is None or k == kind]
            if sel:
                xs.append(M[r["dir"]][:, :, sel].mean(2))
        return np.mean(xs, 0)

    G = {k: gmean(g) for k, g in groups.items()}  # noqa: N806
    show = [(0, "agentview"), (1, "wrist"), (None, "image (both)"), (2, "BOS"), (3, "instruction")]
    fig, axs = plt.subplots(len(G), len(show), figsize=(3.0 * len(show), 4.8 * len(G)), constrained_layout=True)
    for c, (k, name) in enumerate(show):
        ms = [(g[..., 0] + g[..., 1]) if k is None else g[..., k] for g in G.values()]
        vmax = max(float(np.max(ms)), 1e-3)
        for i, gname in enumerate(G):
            im = _heat(axs[i, c], ms[i], vmax, SEQ)
            axs[i, c].set_title(f"{name} | {gname}\nmean {ms[i].mean() * 100:.1f}%", fontsize=7)
        fig.colorbar(im, ax=axs[:, c], shrink=0.2, format=lambda x, _: f"{x * 100:.0f}%")
    fig.suptitle("VLM instruction-token attention share per key type, layer × head (mean over calls, tokens, episodes); "
                 "colour scale shared within a column", fontsize=10)
    fig.savefig(s / "mass_layer_head_mean.png", dpi=90)
    plt.close(fig)
    allm = G["all 36 ep, all tokens"]
    for k, name in [(0, "agentview"), (1, "wrist"), (2, "BOS"), (3, "instruction"), (4, "state"), (5, "template")]:
        flat = allm[..., k]
        top = np.dstack(np.unravel_index(np.argsort(-flat.ravel())[:8], flat.shape))[0]
        stats[f"share_{name}"] = {"mean": round(float(flat.mean()), 4),
                                  "layer_mean": [round(float(x), 4) for x in flat.mean(1)],
                                  "top8_layer_head": [[int(a), int(b), round(float(flat[a, b]), 4)] for a, b in top]}  # fmt: skip
    img = allm[..., 0] + allm[..., 1]
    top = np.dstack(np.unravel_index(np.argsort(-img.ravel())[:10], img.shape))[0]
    stats["share_image"] = {"mean": round(float(img.mean()), 4), "layer_mean": [round(float(x), 4) for x in img.mean(1)],
                            "top10_layer_head": [[int(a), int(b), round(float(img[a, b]), 4)] for a, b in top]}  # fmt: skip
    stats["by_kind_image_mean"] = {k: round(float((G[k][..., 0] + G[k][..., 1]).mean()), 4) for k in G}
    # between-episode consistency of the image share (token mean)
    per_ep = np.stack([(M[r["dir"]][..., 0] + M[r["dir"]][..., 1]).mean(2) for r in rows])
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 5.4), constrained_layout=True)
    im = _heat(axs[0], per_ep.mean(0), float(per_ep.mean(0).max()), SEQ)
    axs[0].set_title("image share, mean of 36 ep", fontsize=8)
    fig.colorbar(im, ax=axs[0], shrink=0.6, format=lambda x, _: f"{x * 100:.0f}%")
    im = _heat(axs[1], per_ep.std(0), float(per_ep.std(0).max()), "Greys")
    axs[1].set_title("between-episode std (pp)", fontsize=8)
    fig.colorbar(im, ax=axs[1], shrink=0.6, format=lambda x, _: f"{x * 100:.1f}")
    fig.suptitle("instruction tokens → both cameras, token mean per episode", fontsize=9)
    fig.savefig(s / "image_share_std.png", dpi=110)
    plt.close(fig)
    # (b) token-position profile: image share per layer for each word kind, suite rows (head mean, token lines)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    for ax, su in zip(axs, ("goal", "spatial", "object"), strict=True):
        for kind, col in (("noun", "#1f77b4"), ("verb", "#d62728"), ("other", "#7f7f7f")):
            ys = [(M[r["dir"]][..., 0] + M[r["dir"]][..., 1]).mean(1)[:, j] for r in rows if r["suite"] == su
                  for j, k in enumerate(E[r["dir"]]["kind"]) if k == kind]  # fmt: skip
            if ys:
                y = np.stack(ys)
                ax.plot(range(NL), y.mean(0), color=col, lw=2, label=f"{kind} (n={len(ys)})")
                ax.fill_between(range(NL), np.percentile(y, 25, 0), np.percentile(y, 75, 0), color=col, alpha=0.15)
        ax.set_title(f"{su}: image share per layer (head mean), line = mean, band = IQR over tokens", fontsize=8)
        ax.set_xlabel("VLM layer")
        ax.set_xticks(range(NL))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f}%")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.savefig(s / "image_share_by_kind_layer.png", dpi=110)
    plt.close(fig)
    # (c) object grounding at call 0
    gr = [g for r in rows for g in grounding(r, E[r["dir"]])]
    stats["grounding"] = {"method": "MuJoCo segmentation of the call-0 scene (vlm_instr_objmask.py), patch coverage; "
                          "lift = (token's attention on the object's patches / its attention on that camera) / "
                          "(object area / 256); control = function tokens of the same sentence on the same mask",
                          "n_token_cam": len(gr), "words": sorted({g["word"] for g in gr})}  # fmt: skip
    fig, axs = plt.subplots(2, 5, figsize=(16, 10.5), constrained_layout=True)
    for ci, cam in enumerate(CAMS):
        gs = [g for g in gr if g["cam"] == cam]
        if not gs:
            continue
        own = np.stack([g["own"] for g in gs])
        fun = np.stack([g["func"] for g in gs])
        sh = np.stack([g["cam_share"] for g in gs])
        oth = np.stack([g["other"] for g in gs])
        lg_own, lg_fun = np.log2(np.maximum(own, 1e-3)), np.log2(np.maximum(fun, 1e-3))
        panels = [("object word → own object\nmean log2 lift", lg_own.mean(0), DIV, 3),
                  ("function words → same object\nmean log2 lift", np.nanmean(lg_fun, 0), DIV, 3),
                  ("object word − function words\n(log2 lift)", (lg_own - lg_fun).mean(0), DIV, 3),
                  ("own object − other named objects\n(same token, log2 lift)",
                   np.nanmean(lg_own - np.log2(np.maximum(oth, 1e-3)), 0), DIV, 3),
                  (f"object word share on {cam}", sh.mean(0), SEQ, None)]  # fmt: skip
        for c, (name, x, cmap, lim) in enumerate(panels):
            ax = axs[ci, c]
            if lim is None:
                im = _heat(ax, x, max(float(x.max()), 1e-3), cmap)
                fig.colorbar(im, ax=ax, shrink=0.5, format=lambda v, _: f"{v * 100:.0f}%")
            else:
                lim2 = max(float(np.nanmax(np.abs(x))), 0.1)
                im = ax.imshow(x, cmap=cmap, vmin=-lim2, vmax=lim2, aspect="auto", interpolation="nearest")
                ax.set_xticks(range(NH), [f"H{h}" for h in range(NH)], fontsize=6)
                ax.set_yticks(range(NL), [f"L{i}" for i in range(NL)], fontsize=6)
                for i in range(NL):
                    for jj in range(NH):
                        ax.text(jj, i, f"{x[i, jj]:.1f}", ha="center", va="center", fontsize=4.5)
                fig.colorbar(im, ax=ax, shrink=0.5)
            ax.set_title(f"{cam} | {name} (n={len(gs)})", fontsize=8)
        frac_up = float((lg_own.mean(0) > 1).mean())
        w = (sh * own).sum(0) / np.maximum(sh.sum(0), 1e-12)
        top = np.dstack(np.unravel_index(np.argsort(-(lg_own - lg_fun).mean(0).ravel())[:8], (NL, NH)))[0]
        stats["grounding"][cam] = {
            "n": len(gs), "median_area": round(float(np.median([g["area"] for g in gs])), 4),
            "cells_mean_log2_lift_gt1": round(frac_up, 3),
            "share_weighted_lift_all_cells": round(float((sh * own).sum() / sh.sum()), 3),
            "share_weighted_lift_func": round(float(np.nansum(sh * fun) / sh.sum()), 3),
            "share_weighted_lift_other_objects": round(float(np.nansum(sh * oth) / sh[~np.isnan(oth)].sum()), 3),
            "n_with_other_objects": int((~np.isnan(oth[:, 0, 0])).sum()),
            "frac_token_cam_own_gt_other_share_weighted": round(float(np.mean([
                (g["cam_share"] * g["own"]).sum() > np.nansum(g["cam_share"] * g["other"]) for g in gs
                if not np.isnan(g["other"]).all()])), 3),
            "top8_cells_own_minus_func_log2": [[int(a), int(b), round(float((lg_own - lg_fun).mean(0)[a, b]), 2),
                                                round(float(own.mean(0)[a, b]), 2), round(float(sh.mean(0)[a, b]), 4)]
                                               for a, b in top],
            "frac_token_cam_own_gt_func_share_weighted": round(float(np.mean([
                (g["cam_share"] * g["own"]).sum() > np.nansum(g["cam_share"] * g["func"]) for g in gs])), 3),
            "layer_share_weighted_lift": [round(float(x), 2) for x in (w * sh.sum(0)).sum(1) / np.maximum(sh.sum(0).sum(1), 1e-12)],
        }  # fmt: skip
    fig.suptitle("Does an object word look at its object? Call 0, VLM layer × head. lift = on-object share of the token's "
                 "camera attention ÷ object area share (1 = chance, log2 0); objects from MuJoCo segmentation",
                 fontsize=9)  # fmt: skip
    fig.savefig(s / "grounding_layer_head.png", dpi=100)
    plt.close(fig)
    # per word table: share-weighted lift per word & camera
    words: dict[str, Any] = {}
    for g in gr:
        k = f"{g['word']}|{g['cam']}"
        w = words.setdefault(k, {"n": 0, "own": 0.0, "func": 0.0, "other": [], "objects": sorted(set(g["objects"]))})
        if not np.isnan(g["other"]).all():
            w["other"].append(float(np.nansum(g["cam_share"] * g["other"]) / g["cam_share"].sum()))
        sh = g["cam_share"]
        w["n"] += 1
        w["own"] += float((sh * g["own"]).sum() / sh.sum())
        w["func"] += float(np.nansum(sh * g["func"]) / sh.sum())
    stats["grounding"]["per_word"] = {k: {"n": v["n"], "lift": round(v["own"] / v["n"], 2),
                                          "func_lift": round(v["func"] / v["n"], 2),
                                          "other_obj_lift": round(float(np.mean(v["other"])), 2) if v["other"] else None,
                                          "objects": v["objects"]}
                                      for k, v in sorted(words.items())}  # fmt: skip
    fig_mask_check(rows, s)
    fig_grounding_examples(rows, E, s)
    # (d) failure − success
    fails = [r for r in rows if r["outcome"] == "fail"]
    succ = {(r["suite"], r["task"]): r for r in rows if r["outcome"] == "success"}
    fig, axs = plt.subplots(len(fails), 4, figsize=(12, 4.6 * len(fails)), constrained_layout=True)
    diffs = []
    for i, r in enumerate(fails):
        rs = succ[r["suite"], r["task"]]
        x = M[r["dir"]].mean(2) - M[rs["dir"]].mean(2)  # token mean (18, 8, 6)
        diffs.append(x)
        for c, (k, name) in enumerate([(0, "agentview"), (1, "wrist"), (2, "BOS"), (3, "instruction")]):
            lim = max(float(np.abs(x[..., k]).max()), 1e-3)
            im = _heat(axs[i, c], x[..., k], lim, DIV, vmin=-lim)
            axs[i, c].set_title(f"{r['task']} i{int(r['init'])} | {name}", fontsize=8)
            fig.colorbar(im, ax=axs[i, c], shrink=0.6, format=lambda v, _: f"{v * 100:+.0f}")
    fig.suptitle("VLM instruction tokens (token mean): failure − success (same task), mean over calls; percentage points",
                 fontsize=10)
    fig.savefig(s / "fail_minus_success_all.png", dpi=90)
    plt.close(fig)
    dd = np.stack(diffs)
    stats["fail_minus_success"] = {
        name: {"max_abs_pp_per_pair": [round(float(np.abs(x[..., k]).max() * 100), 1) for x in diffs],
               "mean_over_pairs_top5": [[int(a), int(b), round(float(dd.mean(0)[a, b, k]), 4)] for a, b in
                                        np.dstack(np.unravel_index(np.argsort(-np.abs(dd.mean(0)[..., k]).ravel())[:5], (NL, NH)))[0]],
               "same_sign_pairs_max": int(np.abs(np.sign(np.round(dd[..., k], 3)).sum(0)).max())}
        for k, name in [(0, "agentview"), (1, "wrist"), (2, "BOS"), (3, "instruction")]
    }  # fmt: skip
    stats["fail_pairs"] = [f"{r['task']} i{int(r['init'])}" for r in fails]
    # suite profile of image share by layer for successes vs failures (token mean)
    (s / "stats.json").write_text(json.dumps(stats, indent=1))
    return stats


def fig_mask_check(rows: list[dict[str, Any]], s: Path) -> None:
    """Object masks on the stored call-0 frame (one success per task) — visual check of the mask alignment."""
    succ = [r for r in rows if r["outcome"] == "success"]
    fig, axs = plt.subplots(6, 10, figsize=(20, 12.5), constrained_layout=True)
    for i, r in enumerate(succ):
        masks, names, meta = objmask_of(r)
        e = load(r)
        wobj = word_objects(e["words"], names, meta["goal"])
        objs = sorted({o for w in wobj for o in w})
        with np.load(r["obs_path"]) as o:
            fr = {"agentview": o["image"][0], "wrist": o["image2"][0]}
        for ci, cam in enumerate(CAMS):
            ax = axs[2 * (i // 10) + ci, i % 10]
            im = fr[cam].astype(np.float32) / 255
            col = np.zeros_like(im)
            cmap = plt.get_cmap("tab10")
            for q, ob in enumerate(objs):
                m = cv2.resize(masks[ob, ci].reshape(P, P), im.shape[1::-1], interpolation=cv2.INTER_NEAREST)
                col += m[..., None] * np.asarray(cmap(q % 10)[:3])[None, None]
            cov = np.clip(col.sum(-1, keepdims=True), 0, 1)
            ax.imshow(np.clip(im * (1 - 0.55 * cov) + 0.55 * col, 0, 1))
            ax.set_xticks([])
            ax.set_yticks([])
            words = [f"{e['words'][w]}→{','.join(names[o].split(':')[-1][:14] for o in ob)}" for w, ob in enumerate(wobj) if ob]
            ax.set_title(f"{r['task']} {cam}\n" + "; ".join(words)[:70], fontsize=6)
    fig.suptitle("object-word masks (patch coverage, call 0) on the stored policy frame; Object-suite frames are lit "
                 "differently from the re-render but the geometry matches (logs/objmask_object_lighting_O1.jpg)", fontsize=9)
    fig.savefig(s / "objmask_check.png", dpi=90)
    plt.close(fig)


def fig_grounding_examples(rows: list[dict[str, Any]], E: dict[str, Any], s: Path) -> None:  # noqa: N803
    """Per success episode: each object word's call-0 agentview attention (head mean, layers 0–17 mean and the best
    layer) with its mask outline."""
    succ = [r for r in rows if r["outcome"] == "success"]
    items = []
    for r in succ:
        masks, names, meta = objmask_of(r)
        e = E[r["dir"]]
        wobj = word_objects(e["words"], names, meta["goal"])
        seen = set()
        for j, w in enumerate(e["widx"]):
            if wobj[w] and w not in seen and e["toks"][j].startswith("▁"):
                seen.add(w)
                items.append((r, j, np.clip(masks[wobj[w], 0].sum(0), 0, 1)))
    ncol = 8
    nrow = -(-len(items) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(2.3 * ncol, 2.5 * nrow), constrained_layout=True, squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for k, (r, j, mk) in enumerate(items):
        ax = axs[k // ncol, k % ncol]
        a = E[r["dir"]]["i2p"][0, :, :, j, :256].astype(np.float32).mean(1)  # (18, 256) head mean, call 0
        lift = (a * mk).sum(-1) / np.maximum(a.sum(-1), 1e-12) / max(mk.mean(), 1e-6)
        best = int(np.argmax(lift * a.sum(-1)))  # layer with the most on-object attention mass
        with np.load(r["obs_path"]) as o:
            fr = o["image"][0]
        img = overlay(fr, a[best].reshape(P, P))
        cnt = cv2.resize((mk.reshape(P, P) > 0.25).astype(np.uint8), fr.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(cnt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cs, -1, (0, 255, 0), 2)
        ax.imshow(img)
        ax.set_title(f"{r['task']} \"{E[r['dir']]['words'][E[r['dir']]['widx'][j]]}\" L{best}\n"
                     f"lift {lift[best]:.1f} share {a[best].sum() * 100:.1f}%", fontsize=7)  # fmt: skip
    fig.suptitle("call 0, agentview: object word's head-mean attention at the layer with the most on-object attention; "
                 "green = object mask (≥25% patch coverage)", fontsize=9)
    fig.savefig(s / "grounding_examples.png", dpi=90)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default=None)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    with open(out / "episodes.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    succ = {(r["suite"], r["task"]): r for r in rows if r["outcome"] == "success"}
    res = {}
    if not a.summary_only:
        jobs = [(r, succ[r["suite"], r["task"]] if r["outcome"] == "fail" else None, out, not a.no_video) for r in rows
                if not a.only or any(s in r["dir"] for s in a.only.split(","))]  # fmt: skip
        with Pool(min(a.workers, 8)) as pool:
            res = {x["dir"]: x for x in pool.imap_unordered(do_episode, jobs)}
            for x in res.values():
                print("[figs]", x["dir"], x["key_calls"], flush=True)
        if a.only:
            return
    stats = summary(rows, out)
    print(json.dumps({k: v for k, v in stats.items() if k.startswith("share_image") or k == "by_kind_image_mean"}, indent=1))
    checks = {p["dir"]: p for p in json.loads((out / "checks.json").read_text())["per_episode"]} if (out / "checks.json").exists() else {}
    cols = ["suite", "task", "init", "outcome", "instruction", "n_calls", "grasp_call", "release_call", "key_calls",
            "tokens", "dir", "n_files", "vlm_seg_bit_equal", "i2p_maxdiff_t035", "i2p_maxdiff_full", "masked_max",
            "cache_path"]  # fmt: skip
    with open(out / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in rows:
            d = out / r["dir"]
            c = checks.get(r["dir"], {})
            z = np.load(r["cache_path"])
            kc = res[r["dir"]]["key_calls"] if r["dir"] in res else ";".join(f"{x}:{k}" for x, k in key_calls(r, int(r["n_calls"])))
            w.writerow({**{k: r[k] for k in cols if k in r}, "key_calls": kc,
                        "tokens": " ".join(label([str(t) for t in z["instr_tok"]])),
                        "n_files": len(list(d.iterdir())) if d.exists() else 0,
                        **{k: c.get(k, "") for k in ("vlm_seg_bit_equal", "i2p_maxdiff_t035", "i2p_maxdiff_full", "masked_max")}})  # fmt: skip


if __name__ == "__main__":
    main()
