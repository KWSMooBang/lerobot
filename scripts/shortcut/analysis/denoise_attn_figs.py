# ruff: noqa: N803, N806
"""T047 stage 2b (CPU): the four analyses as figures, tables and numbers.json, from <cache>/agg/agg.npz.

  1 head × step       figures/<suite>/1_*.png, figures/compare/1_*.png, tables/head_step_delta.csv, head_role_flip.csv
  2 situations        2_* (by suite, phase, cand31 outcome)
  3 image per step    3_* (overlays of example episodes at key calls, phase means, gripper/object/destination-centred
                      maps, region enrichment, wrist finger band)
  4 action decided    4_* (distance of x̂(step k) to the final chunk, decided step, attention vs decided step)
Step k = 0 (noisiest, t = 1) … 9 (last, t = 0.1).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from denoise_attn_common import (  # noqa: E402
    AG_HEADS,
    AG_MAPS,
    CACHE,
    COMP,
    GROUPS,
    HEAD_LAYERS,
    KEY_HEADS,
    NH,
    NL,
    NS,
    OUT,
    PHASES,
    SERIES,
    STEP_T,
    SUITES,
    TYPES,
    WR_HEADS,
    WR_MAPS,
    P,
    camera_matrix,
    ci95,
    events,
    key_calls,
    load_steps,
    project,
    read_episodes,
)  # fmt: skip

FIG = OUT / "figures"
TAB = OUT / "tables"
# reference categorical palette (dataviz skill, light mode), fixed order
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TYPE_COLOR = dict(zip(TYPES, CAT, strict=False))
SUITE_COLOR = dict(zip(SUITES, CAT, strict=False))
PHASE_COLOR = dict(zip(PHASES + ["all calls"], [CAT[0], CAT[1], CAT[2], "#666666"], strict=True))
OUTC = ["new", "trained", "nothing", "train10"]
OUTC_COLOR = dict(zip(OUTC, [CAT[2], CAT[1], "#8a8a8a", CAT[0]], strict=True))
COMP_COLOR = dict(zip(COMP, [CAT[0], CAT[6], CAT[3]], strict=True))
REG_COLOR = {"gripper": CAT[7], "object": CAT[5], "destination": CAT[0]}
MAIN_TYPES = ["agentview", "wrist", "instruction", "state", "action"]
TAUS = (0.025, 0.05, 0.1)
TAU = 0.05
STEPS = np.arange(NS)
STEP_LABEL = [str(k) for k in range(NS)]  # t = 1 − k/10 is stated in the axis titles
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.6, "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "lines.linewidth": 2, "savefig.dpi": 130,
})  # fmt: skip
NUM: dict[str, Any] = {}


# ------------------------------------------------------------------------------------------- data


class Data:
    def __init__(self, agg: str = "agg.npz") -> None:
        rows = {r["dir"]: r for r in read_episodes(OUT)}
        z = np.load(CACHE / "agg" / agg)
        self.z = {k: z[k] for k in z.files}
        self.rows = [rows[d] for d in self.z["dirs"]]
        if agg == "agg.npz" and len(self.rows) != len(rows):
            raise SystemExit(f"agg.npz has {len(self.rows)} of {len(rows)} episodes")
        self.suite = np.array([r["suite"] for r in self.rows])
        self.group = np.array([r["group"] for r in self.rows])
        self.out3 = np.array([r["outcome3"] for r in self.rows])
        self.ep = self.z["ep"]
        self.E = len(self.rows)
        self.bounds = np.searchsorted(self.ep, np.arange(self.E + 1))
        # decided step per call / comp / tau
        xd = self.z["xd"]
        self.decided = {tau: decided_step(xd, tau) for tau in TAUS}

    def eps(
        self, suite: str | None = None, group: str | None = "train10", out3: str | None = None
    ) -> np.ndarray:
        m = np.ones(self.E, bool)
        if suite:
            m &= self.suite == suite
        if group:
            m &= self.group == group
        if out3:
            m &= self.out3 == out3
        return np.where(m)[0]

    def calls_of(self, eps: np.ndarray) -> np.ndarray:
        return np.isin(self.ep, eps)

    def ep_avg(self, x: np.ndarray, call_mask: np.ndarray | None = None) -> np.ndarray:
        """Per-call x (N, ...) → per-episode nan-mean (E, ...) over the calls in call_mask."""
        out = np.full((self.E, *x.shape[1:]), np.nan)
        for e in range(self.E):
            lo, hi = self.bounds[e], self.bounds[e + 1]
            xe = x[lo:hi] if call_mask is None else x[lo:hi][call_mask[lo:hi]]
            if len(xe):
                with np.errstate(invalid="ignore"), _Quiet():
                    out[e] = np.nanmean(xe, 0)
        return out


class _Quiet:
    def __enter__(self) -> None:
        import warnings

        self.c = warnings.catch_warnings()
        self.c.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *a: Any) -> None:
        self.c.__exit__(*a)


def decided_step(xd: np.ndarray, tau: float) -> np.ndarray:
    """(N, 10, 3) distances → (N, 3): first step k with distance < tau at k and every later step."""
    below = xd < tau
    tail = np.flip(np.cumprod(np.flip(below, 1), 1), 1).astype(bool)  # below at k and all later steps
    return np.argmax(tail, 1)  # step 9 is always below (distance 0)


def series_of(m: np.ndarray) -> np.ndarray:
    """(..., 10, 18, 8, 7) → (..., 10, S, 7) for SERIES."""
    out = [m[..., lo:hi, :, :].mean((-3, -2)) for _, lo, hi in GROUPS]
    out += [m[..., L, h, :] for L, h, _ in KEY_HEADS]
    return np.stack(out, -2)


def save(fig: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def band(
    ax: Any, x: np.ndarray, data: np.ndarray, color: str, label: str | None = None, ls: str = "-"
) -> np.ndarray:
    """Mean over episodes (axis 0) with a bootstrap 95 % band; returns the mean."""
    m, lo, hi = ci95(data)
    ax.fill_between(x, lo, hi, color=color, alpha=0.18, lw=0)
    ax.plot(x, m, color=color, label=label, ls=ls)
    return m


def step_axis(ax: Any, labels: bool = True) -> None:
    ax.set_xticks(STEPS)
    ax.set_xticklabels(STEP_LABEL if labels else [str(k) for k in STEPS], fontsize=7)
    ax.set_xlim(-0.3, NS - 0.7)


def ser_title(i: int) -> str:
    if i < len(GROUPS):
        return f"{GROUPS[i][0]} (head mean)"
    L, h, t = KEY_HEADS[i - len(GROUPS)]
    return f"L{L} H{h} ({t} head)"


# ------------------------------------------------------------------------------------------- 1 head × step


def fig1(D: Data) -> None:
    rows_delta, rows_flip = [], []
    deltas = {}
    for s in SUITES:
        e = D.eps(s)
        em = D.z["ep_mean"][e] * 100  # (n, 10, 18, 8, 7) %
        d = em[:, -1] - em[:, 0]
        deltas[s] = d.mean(0)
        dm, lo, hi = ci95(d)
        m0, m9 = em[:, 0].mean(0), em[:, -1].mean(0)
        for L in range(NL):
            for h in range(NH):
                for j, t in enumerate(TYPES):
                    rows_delta.append({"suite": s, "layer": L, "head": h, "type": t, "step0_pct": round(m0[L, h, j], 2),
                                       "step9_pct": round(m9[L, h, j], 2), "delta_pp": round(dm[L, h, j], 2),
                                       "ci_lo": round(lo[L, h, j], 2), "ci_hi": round(hi[L, h, j], 2)})  # fmt: skip
                a, b = int(m0[L, h].argmax()), int(m9[L, h].argmax())
                rows_flip.append({"suite": s, "layer": L, "head": h, "dominant_step0": TYPES[a],
                                  "share_step0_pct": round(m0[L, h, a], 1), "dominant_step9": TYPES[b],
                                  "share_step9_pct": round(m9[L, h, b], 1), "flips": int(a != b),
                                  "max_abs_delta_pp": round(float(np.abs(dm[L, h]).max()), 1),
                                  "type_max_abs_delta": TYPES[int(np.abs(dm[L, h]).argmax())]})  # fmt: skip
        # a) Δ maps
        fig, axs = plt.subplots(1, 7, figsize=(17, 4.6))
        for j, t in enumerate(TYPES):
            ax = axs[j]
            v = deltas[s][..., j]
            vm = max(np.abs(v).max(), 1)
            ax.imshow(v, cmap="RdBu_r", vmin=-vm, vmax=vm, aspect="auto")
            for L in range(NL):
                for h in range(NH):
                    if abs(v[L, h]) >= max(3, 0.25 * vm):
                        ax.text(h, L, f"{v[L, h]:+.0f}", ha="center", va="center", fontsize=6,
                                color="white" if abs(v[L, h]) > 0.6 * vm else INK)  # fmt: skip
            ax.set_title(f"{t}\nmean {m0[..., j].mean():.1f}→{m9[..., j].mean():.1f}%  (±{vm:.0f} pp)")
            ax.set_xticks(range(NH))
            ax.set_xticklabels([f"H{h}" for h in range(NH)], fontsize=6)
            ax.set_yticks(range(NL))
            ax.set_yticklabels([f"L{L}" for L in range(NL)] if j == 0 else [], fontsize=6)
            ax.grid(False)
        fig.suptitle(f"{s} train10 (n={len(e)} ep): share at last step (9) − first step (0), percentage points. "
                     "red = more at the last step, blue = less. colour range per panel", fontsize=10)  # fmt: skip
        save(fig, FIG / s / "1_delta_layer_head.png")
        # b) key heads: stacked composition per step
        S = series_of(D.z["ep_mean"][e]) * 100  # (n, 10, S, 7)
        kh = list(range(len(GROUPS), len(SERIES)))
        fig, axs = plt.subplots(2, 6, figsize=(17, 6.2), sharey=True)
        for ax, i in zip(axs.flat, kh, strict=False):
            mean = S[:, :, i].mean(0)
            bottom = np.zeros(NS)
            for j, t in enumerate(TYPES):
                ax.bar(STEPS, mean[:, j], bottom=bottom, color=TYPE_COLOR[t], width=0.8, edgecolor="white", lw=0.6,
                       label=t)  # fmt: skip
                bottom += mean[:, j]
            ax.set_title(ser_title(i))
            step_axis(ax, labels=False)
            ax.grid(False)
        axs.flat[-1].axis("off")
        h_, l_ = axs.flat[0].get_legend_handles_labels()
        axs.flat[-1].legend(h_, l_, loc="center", title="input type")
        fig.supxlabel("denoising step (0 = noisiest, t = 1 … 9 = last, t = 0.1)")
        fig.supylabel("share of the head's attention (%)")
        fig.suptitle(
            f"{s} train10: key heads — where each head's attention goes, per denoising step (mean of {len(e)} ep)"
        )
        save(fig, FIG / s / "1_key_heads_stacked.png")
        # c) key heads: main type with 95 % CI + the two types that change most
        fig, axs = plt.subplots(2, 6, figsize=(17, 6.2))
        for ax, i in zip(axs.flat, kh, strict=False):
            L, h, t0 = KEY_HEADS[i - len(GROUPS)]
            dd = np.abs(S[:, -1, i] - S[:, 0, i]).mean(0)
            show = [TYPES.index(t0)] + [j for j in np.argsort(-dd) if j != TYPES.index(t0)][:2]
            for j in show:
                band(ax, STEPS, S[:, :, i, j], TYPE_COLOR[TYPES[j]], TYPES[j])
            ax.set_title(ser_title(i))
            ax.legend(fontsize=7)
            step_axis(ax, labels=False)
        axs.flat[-1].axis("off")
        fig.supxlabel("denoising step (0 = noisiest, t = 1 … 9 = last, t = 0.1; t = 1 − step/10)")
        fig.supylabel("share (%), mean ± 95 % CI over episodes")
        fig.suptitle(f"{s} train10: key heads — main type and the two types that change most across steps")
        save(fig, FIG / s / "1_key_heads_profile.png")
    # compare: Δ maps per type, suites side by side
    for j, t in enumerate(TYPES):
        vm = max(max(np.abs(deltas[s][..., j]).max() for s in SUITES), 1)
        fig, axs = plt.subplots(1, 4, figsize=(9, 4.6))
        for ax, s in zip(axs, SUITES, strict=False):
            v = deltas[s][..., j]
            im = ax.imshow(v, cmap="RdBu_r", vmin=-vm, vmax=vm, aspect="auto")
            for L in range(NL):
                for h in range(NH):
                    if abs(v[L, h]) >= max(3, 0.25 * vm):
                        ax.text(h, L, f"{v[L, h]:+.0f}", ha="center", va="center", fontsize=6,
                                color="white" if abs(v[L, h]) > 0.6 * vm else INK)  # fmt: skip
            ax.set_title(s)
            ax.set_xticks(range(NH))
            ax.set_xticklabels([f"H{h}" for h in range(NH)], fontsize=6)
            ax.set_yticks(range(NL))
            ax.set_yticklabels([f"L{L}" for L in range(NL)] if s == "goal" else [], fontsize=6)
            ax.grid(False)
        fig.colorbar(im, ax=axs, shrink=0.7, label="last − first step (pp)")
        fig.suptitle(
            f"{t}: share at step 9 − step 0 per layer × head, train10 of each suite (shared colour range)"
        )
        save(fig, FIG / "compare" / f"1_delta_{t}.png")
    # compare: key heads main type per suite
    fig, axs = plt.subplots(2, 6, figsize=(17, 6.2))
    for ax, (L, h, t) in zip(axs.flat, KEY_HEADS, strict=False):
        j = TYPES.index(t)
        for s in SUITES:
            e = D.eps(s)
            S = D.z["ep_mean"][e][:, :, L, h, j] * 100
            band(ax, STEPS, S, SUITE_COLOR[s], s)
        ax.set_title(f"L{L} H{h}: {t} share")
        step_axis(ax, labels=False)
    axs.flat[0].legend(fontsize=7)
    axs.flat[-1].axis("off")
    fig.supxlabel("denoising step (0 = noisiest, t = 1 … 9 = last, t = 0.1; t = 1 − step/10)")
    fig.supylabel("share (%), mean ± 95 % CI over episodes")
    fig.suptitle("Key heads: their main input type across denoising steps, by suite (train10)")
    save(fig, FIG / "compare" / "1_key_heads_by_suite.png")
    TAB.mkdir(parents=True, exist_ok=True)
    for name, rows in (("head_step_delta.csv", rows_delta), ("head_role_flip.csv", rows_flip)):
        with open(TAB / name, "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    # numbers
    n1: dict[str, Any] = {}
    for s in SUITES:
        flips = [r for r in rows_flip if r["suite"] == s and r["flips"]]
        top = sorted((r for r in rows_delta if r["suite"] == s), key=lambda r: -abs(r["delta_pp"]))[:8]
        kh = {}
        for L, h, t in KEY_HEADS:
            r = next(
                x
                for x in rows_delta
                if x["suite"] == s and x["layer"] == L and x["head"] == h and x["type"] == t
            )
            ra = next(
                x
                for x in rows_delta
                if x["suite"] == s and x["layer"] == L and x["head"] == h and x["type"] == "action"
            )
            kh[f"L{L}H{h}_{t}"] = {"step0": r["step0_pct"], "step9": r["step9_pct"], "delta": r["delta_pp"],
                                   "ci": [r["ci_lo"], r["ci_hi"]], "action_step0": ra["step0_pct"], "action_step9": ra["step9_pct"]}  # fmt: skip
        n1[s] = {"n_role_flips": len(flips), "role_flips": [f"L{r['layer']}H{r['head']} {r['dominant_step0']}({r['share_step0_pct']})→{r['dominant_step9']}({r['share_step9_pct']})" for r in flips],
                 "top_abs_delta": [f"L{r['layer']}H{r['head']} {r['type']} {r['step0_pct']}→{r['step9_pct']} ({r['delta_pp']:+})" for r in top],
                 "key_heads": kh}  # fmt: skip
    NUM["1_head_step"] = n1


# ------------------------------------------------------------------------------------------- 2 situations


def _grid_types_series(D: Data, groups: dict[str, tuple[np.ndarray, str]], title: str, path: Path,
                       ser_idx: list[int] | None = None, types: list[str] | None = None) -> dict:  # fmt: skip
    """rows = types, cols = series; lines = groups {label: (per-episode series (n, 10, S, 7), colour)}."""
    ser_idx = ser_idx if ser_idx is not None else list(range(len(GROUPS)))
    types = types or MAIN_TYPES
    fig, axs = plt.subplots(
        len(types), len(ser_idx), figsize=(3.3 * len(ser_idx), 2.3 * len(types)), squeeze=False
    )
    res: dict[str, Any] = {}
    for r_, t in enumerate(types):
        j = TYPES.index(t)
        for c_, i in enumerate(ser_idx):
            ax = axs[r_, c_]
            for lab, (x, col) in groups.items():
                if len(x) == 0:
                    continue
                m = band(ax, STEPS, x[:, :, i, j] * 100, col, f"{lab} (n={len(x)})")
                res.setdefault(lab, {})[f"{SERIES[i]}|{t}"] = [round(float(m[0]), 2), round(float(m[-1]), 2)]
            step_axis(ax, labels=r_ == len(types) - 1)
            if r_ == 0:
                ax.set_title(ser_title(i))
            if c_ == 0:
                ax.set_ylabel(f"{t} (%)")
    axs[0, 0].legend(fontsize=7)
    fig.supxlabel("denoising step (0 = noisiest, t = 1 … 9 = last, t = 0.1)")
    fig.suptitle(title + "  — lines: mean over episodes, band: bootstrap 95 % CI", fontsize=10)
    save(fig, path)
    return res


def fig2(D: Data) -> None:
    n2: dict[str, Any] = {"suite": {}, "phase": {}, "outcome": {}}
    kh_idx = list(range(len(GROUPS), len(SERIES)))
    for s in SUITES:
        e = D.eps(s)
        S = series_of(D.z["ep_mean"][e])
        # all types per series
        fig, axs = plt.subplots(3, 5, figsize=(17, 9))
        for ax, i in zip(axs.flat, range(len(SERIES)), strict=False):
            for j, t in enumerate(TYPES):
                band(ax, STEPS, S[:, :, i, j] * 100, TYPE_COLOR[t], t)
            ax.set_title(ser_title(i))
            step_axis(ax, labels=False)
        axs.flat[0].legend(fontsize=7)
        fig.supxlabel("denoising step (0 = noisiest, t = 1 … 9 = last, t = 0.1; t = 1 − step/10)")
        fig.supylabel("share of attention (%)")
        fig.suptitle(
            f"{s} train10 (n={len(e)}): share of each input type per denoising step; layer groups (head mean) and key heads"
        )
        save(fig, FIG / s / "2_types_by_step.png")
        # by phase
        ph = series_of(D.z["ep_phase"][e])  # (n, 3, 10, S, 7)
        groups = {
            p: (ph[:, k][~np.isnan(ph[:, k]).reshape(len(e), -1).any(1)], PHASE_COLOR[p])
            for k, p in enumerate(PHASES)
        }
        n_ev = {p: len(v[0]) for p, v in groups.items()}
        n_noev = int(sum(np.isnan(D.z["ep_phase"][x, 0]).all() for x in e))
        title = (f"{s} train10 by phase (T025 events): episodes with the phase {n_ev}; "
                 f"{n_noev} of {len(e)} episodes have no grasp event and are left out")  # fmt: skip
        if s == "long":
            title += "\nLong: events are the FIRST grasp / release only; 'after release' includes the second object"
        n2["phase"][s] = {"n_episodes": n_ev, "no_grasp_event": n_noev,
                          "lines": _grid_types_series(D, groups, title, FIG / s / "2_phase.png")}  # fmt: skip
        _grid_types_series(D, groups, title, FIG / s / "2_phase_key_heads.png", ser_idx=kh_idx[:6])
        _grid_types_series(D, groups, title, FIG / s / "2_phase_key_heads_b.png", ser_idx=kh_idx[6:])
    # compare suites
    groups = {s: (series_of(D.z["ep_mean"][D.eps(s)]), SUITE_COLOR[s]) for s in SUITES}
    n2["suite"] = _grid_types_series(D, groups, "Suites compared (train10)", FIG / "compare" / "2_suites.png")
    _grid_types_series(
        D,
        groups,
        "Suites compared (train10), key heads",
        FIG / "compare" / "2_suites_key_heads.png",
        ser_idx=kh_idx[:6],
    )
    _grid_types_series(
        D,
        groups,
        "Suites compared (train10), key heads",
        FIG / "compare" / "2_suites_key_heads_b.png",
        ser_idx=kh_idx[6:],
    )
    # phase compare: each suite's phase lines in one figure per type (all L)
    fig, axs = plt.subplots(len(MAIN_TYPES), 4, figsize=(13, 11), sharey="row")
    for c_, s in enumerate(SUITES):
        ph = series_of(D.z["ep_phase"][D.eps(s)])
        for r_, t in enumerate(MAIN_TYPES):
            ax = axs[r_, c_]
            for k, p in enumerate(PHASES):
                x = ph[:, k]
                x = x[~np.isnan(x).reshape(len(x), -1).any(1)]
                if len(x):
                    band(ax, STEPS, x[:, :, 3, TYPES.index(t)] * 100, PHASE_COLOR[p], f"{p} (n={len(x)})")
            step_axis(ax, labels=r_ == len(MAIN_TYPES) - 1)
            if r_ == 0:
                ax.set_title(s)
                ax.legend(fontsize=6)
            if c_ == 0:
                ax.set_ylabel(f"{t} (%)")
    fig.suptitle("All-layer head mean by phase, per suite (train10, episodes with a grasp event)")
    save(fig, FIG / "compare" / "2_phase_suites.png")
    # cand31 outcome
    groups = {o: (series_of(D.z["ep_mean"][D.eps("goal", "cand31", o)]), OUTC_COLOR[o]) for o in OUTC[:3]}
    groups["train10"] = (
        series_of(D.z["ep_mean"][D.eps("goal", "train10", "success")]),
        OUTC_COLOR["train10"],
    )
    t_ = ("Goal cand31 by outcome (new = new goal reached, trained = a training task's goal instead, nothing = neither); "
          "train10 = Goal training tasks, successful episodes")  # fmt: skip
    n2["outcome"] = _grid_types_series(D, groups, t_, FIG / "goal" / "2_outcome_cand31.png")
    _grid_types_series(D, groups, t_, FIG / "goal" / "2_outcome_cand31_key_heads.png", ser_idx=kh_idx[:6])
    _grid_types_series(D, groups, t_, FIG / "goal" / "2_outcome_cand31_key_heads_b.png", ser_idx=kh_idx[6:])
    _grid_types_series(D, groups, t_, FIG / "compare" / "2_outcome_cand31.png")
    # differences between outcomes: per step, new − trained with CI
    fig, axs = plt.subplots(1, len(MAIN_TYPES), figsize=(17, 3.2))
    diff_res = {}
    for ax, t in zip(axs, MAIN_TYPES, strict=True):
        j = TYPES.index(t)
        for i, ls in ((3, "-"), (0, "--")):
            a = groups["new"][0][:, :, i, j] * 100
            b = groups["trained"][0][:, :, i, j] * 100
            rng = np.random.default_rng(0)
            bs = np.stack(
                [
                    a[rng.integers(0, len(a), len(a))].mean(0) - b[rng.integers(0, len(b), len(b))].mean(0)
                    for _ in range(1000)
                ]
            )
            m = a.mean(0) - b.mean(0)
            ax.fill_between(STEPS, *np.percentile(bs, [2.5, 97.5], 0), color=CAT[2], alpha=0.18, lw=0)
            ax.plot(STEPS, m, color=CAT[2], ls=ls, label=SERIES[i])
            diff_res[f"{SERIES[i]}|{t}"] = [round(float(m[0]), 2), round(float(m[-1]), 2)]
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(f"{t}: new − trained (pp)")
        step_axis(ax, labels=False)
        ax.legend(fontsize=7)
    fig.suptitle(
        "Goal cand31: new − trained per denoising step (solid all layers, dashed L0–5), 95 % bootstrap CI"
    )
    save(fig, FIG / "goal" / "2_outcome_new_minus_trained.png")
    n2["outcome_new_minus_trained_step0_step9"] = diff_res
    NUM["2_situations"] = n2


# ------------------------------------------------------------------------------------------- 3 image per step


def _overlay(img: np.ndarray, m: np.ndarray, q: float = 97) -> np.ndarray:
    v = np.clip(m / max(np.percentile(m, q), 1e-12), 0, 1)
    v = cv2.resize(v.astype(np.float32), img.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    rgb = plt.get_cmap("inferno")(v)[..., :3] * 255
    a = (0.15 + 0.7 * v)[..., None]
    return (img * (1 - a) + rgb * a).astype(np.uint8)


def _txt(img: np.ndarray, s: str, xy: tuple[int, int], scale: float = 0.38, color=(255, 255, 255)) -> None:
    if color == (255, 255, 255):  # light text on a picture: dark outline
        cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


EX_STEPS = (0, 4, 9)
TILE = 150


def example_one(args: tuple[dict[str, str], str]) -> str:
    """One example episode: for each camera, rows = 5 key calls, cols = maps × steps {0, 4, 9}."""
    r, outdir = args
    z = np.load(r["cache_path"])
    img, img_head = z["img"], z["img_head"]
    with np.load(r["obs_path"]) as o:
        frames = {"agentview": o["image"], "wrist": o["image2"]}
        t = o["t"]
    C = len(t)
    kc = key_calls(r, C)
    st = load_steps(r)
    E = st["eef_pos"].astype(np.float64)
    ti = np.minimum(t, len(E) - 1)
    Pm = camera_matrix(r)
    g, rl = events(r)
    marks = {"gripper": None, "object": project(Pm, E[ti[g]]) if g is not None else None,
             "destination": project(Pm, E[ti[rl]]) if rl is not None else None}  # fmt: skip
    col = {"gripper": (236, 70, 71), "object": (0, 138, 23), "destination": (37, 125, 224)}
    for cam_i, cam in enumerate(("agentview", "wrist")):
        heads = AG_HEADS if cam == "agentview" else WR_HEADS
        names = AG_MAPS if cam == "agentview" else WR_MAPS
        sl = slice(cam_i * 256, (cam_i + 1) * 256)
        for part, idx in (
            ("groups", range(len(GROUPS))),
            ("heads", range(len(GROUPS), len(GROUPS) + len(heads))),
        ):
            cols = [(i, k) for i in idx for k in EX_STEPS]
            LM, TM = 110, 60
            W, H = LM + len(cols) * TILE, TM + len(kc) * TILE
            canvas = np.full((H, W, 3), 255, np.uint8)
            for ci, (i, k) in enumerate(cols):
                x0 = LM + ci * TILE
                if k == EX_STEPS[0]:
                    _txt(canvas, names[i], (x0 + 4, 20), 0.5, (25, 25, 25))
                _txt(canvas, f"step {k} (t={STEP_T[k]:.1f})", (x0 + 4, 45), 0.42, (90, 90, 90))
            for ri, (c, lab) in enumerate(kc):
                y0 = TM + ri * TILE
                _txt(canvas, f"call {c}", (6, y0 + 60), 0.5, (25, 25, 25))
                _txt(canvas, lab, (6, y0 + 82), 0.45, (90, 90, 90))
                base = frames[cam][c].copy()
                if cam == "agentview":
                    pts = dict(marks, gripper=project(Pm, E[ti[c]]))
                for ci, (i, k) in enumerate(cols):
                    if i < len(GROUPS):
                        lo, hi = GROUPS[i][1], GROUPS[i][2]
                        m = img[c, k, lo:hi, sl].astype(np.float32).mean(0)
                    else:
                        L, h = heads[i - len(GROUPS)]
                        m = img_head[c, k, HEAD_LAYERS.index(L), h, sl].astype(np.float32)
                    share = float(m.sum()) * 100
                    tile = _overlay(base, m.reshape(P, P))
                    if cam == "agentview":
                        for nm, p in pts.items():
                            if p is not None:
                                cv2.circle(tile, (int(p[1]), int(p[0])), 16, col[nm], 3)
                    tile = cv2.resize(tile, (TILE - 4, TILE - 4), interpolation=cv2.INTER_AREA)
                    _txt(tile, f"{share:.1f}%", (4, 14), 0.42)
                    x0 = LM + ci * TILE
                    canvas[y0 + 2 : y0 + TILE - 2, x0 + 2 : x0 + TILE - 2] = tile
            head = f"{r['dir']} | {r['instruction']} | grasp call {r['grasp_call'] or '-'}, release {r['release_call'] or '-'}"
            footer = np.full((40, W, 3), 255, np.uint8)
            _txt(footer, head, (6, 16), 0.45, (25, 25, 25))
            if cam == "agentview":
                _txt(
                    footer,
                    "circles: red = gripper (eef at this call), green = object (eef at grasp), blue = destination (eef at release)",
                    (6, 34),
                    0.4,
                    (90, 90, 90),
                )
            out = np.concatenate([footer, canvas])
            p = Path(outdir) / f"3_example_{r['dir'].replace('/', '_')}_{cam}_{part}.jpg"
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    return r["dir"]


def pick_examples(D: Data) -> list[dict[str, str]]:
    ex = []
    for s in SUITES:
        cand = [r for i, r in enumerate(D.rows) if i in set(D.eps(s)) and r["outcome3"] == "success"
                and all(x is not None for x in events(r))]  # fmt: skip
        tasks = []
        for r in cand:
            if r["task"] not in tasks:
                tasks.append(r["task"])
        for tk in tasks[:2]:
            ex.append(next(r for r in cand if r["task"] == tk))
    # cand31: one new, one trained (same candidate if possible)
    for o in ("new", "trained"):
        c = [
            r
            for i, r in enumerate(D.rows)
            if r["group"] == "cand31" and r["outcome3"] == o and all(x is not None for x in events(r))
        ]
        if c:
            ex.append(c[0])
    return ex


def fig3(D: Data, workers: int) -> None:
    n3: dict[str, Any] = {}
    # examples
    ex = pick_examples(D)
    jobs = [(r, str(FIG / ("goal" if r["group"] == "cand31" else r["suite"]) / "3_examples")) for r in ex]
    with ProcessPoolExecutor(workers) as pool:
        done = list(pool.map(example_one, jobs))
    n3["examples"] = done
    reg, area, ph = D.z["ag_reg"], D.z["ag_area"], D.z["phase"]
    enr = reg / area[:, None, None, :]
    d_obj, d_dst = D.z["d_obj"], D.z["d_dst"]
    sit = {
        "before grasp (gripper ≥ 3 patches from the object)": (ph == 0) & (d_obj >= 3),
        "carrying (gripper ≥ 3 patches from the destination)": (ph == 1) & (d_dst >= 3),
    }
    sit_regions = [("gripper", "object"), ("gripper", "destination")]
    for s in SUITES:
        e = D.eps(s)
        cm = D.calls_of(e)
        # region enrichment
        fig, axs = plt.subplots(2, len(AG_MAPS), figsize=(2.6 * len(AG_MAPS), 5.6), sharey="row")
        res_s: dict[str, Any] = {}
        for r_, ((sname, smask), regs) in enumerate(zip(sit.items(), sit_regions, strict=True)):
            for c_, mname in enumerate(AG_MAPS):
                ax = axs[r_, c_]
                for rg in regs:
                    j = ["gripper", "object", "destination"].index(rg)
                    x = D.ep_avg(enr[:, :, c_, j], cm & smask)[e]
                    x = x[~np.isnan(x).any(1)]
                    if len(x):
                        m = band(ax, STEPS, x, REG_COLOR[rg], f"{rg} (n={len(x)} ep)")
                        res_s[f"{sname.split(' (')[0]}|{mname}|{rg}"] = [
                            round(float(m[0]), 2),
                            round(float(m[-1]), 2),
                        ]
                ax.axhline(1, color=INK2, lw=0.8, ls=":")
                step_axis(ax, labels=False)
                if r_ == 0:
                    ax.set_title(mname)
                if c_ == 0:
                    ax.set_ylabel(sname.replace(" (", "\n("), fontsize=8)
            axs[r_, 0].legend(fontsize=7)
        fig.supxlabel("denoising step (0 = noisiest, t = 1 … 9 = last, t = 0.1; t = 1 − step/10)")
        fig.suptitle(f"{s} train10: agentview attention inside a 1.5-patch disk around each point ÷ the disk's area "
                     "(1 = chance, dotted). Gripper = eef at the call, object = eef at the grasp call, destination = eef at "
                     "the release call, projected with the sim camera", fontsize=9)  # fmt: skip
        save(fig, FIG / s / "3_region_enrichment.png")
        n3.setdefault("enrichment", {})[s] = res_s
        # centred crops (gripper all calls, object before grasp, destination carrying)
        for name, arr, sub in (("gripper", D.z["crop_grip"][e][:, 3], "all calls"), ("object", D.z["crop_obj"][e], "calls before grasp"),
                               ("destination", D.z["crop_dst"][e], "carrying calls")):  # fmt: skip
            with _Quiet():
                mean = np.nanmean(arr, 0)  # (10, M, 11, 11)
            n_ok = int((~np.isnan(arr).all((1, 2, 3, 4))).sum())
            fig, axs = plt.subplots(len(AG_MAPS), NS, figsize=(NS * 1.2, len(AG_MAPS) * 1.25))
            for mi, mname in enumerate(AG_MAPS):
                vmax = np.nanmax(mean[:, mi]) if np.isfinite(mean[:, mi]).any() else 1
                for k in range(NS):
                    ax = axs[mi, k]
                    ax.imshow(mean[k, mi] * 100, cmap="Blues", vmin=0, vmax=vmax * 100)
                    ax.plot(5, 5, "+", color=CAT[7], ms=7, mew=1.5)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    ax.grid(False)
                    c5 = mean[k, mi, 4:7, 4:7]
                    ax.set_title(f"{np.nansum(c5) * 100:.0f}%", fontsize=7, pad=2)
                    if k == 0:
                        ax.set_ylabel(mname, fontsize=7)
                    if mi == len(AG_MAPS) - 1:
                        ax.set_xlabel(f"step {k}", fontsize=7)
            fig.suptitle(f"{s} train10: agentview attention centred on the {name} (+), {sub}, {n_ok} ep. "
                         f"11 × 11 patches; colour = share of the camera's attention per patch (row-wise scale); "
                         f"number = share in the 3 × 3 patches at the centre", fontsize=8)  # fmt: skip
            save(fig, FIG / s / f"3_centred_{name}.png")
        # phase-mean overlays on the mean frame
        for cam, key, names in (("agentview", "ph_ag", AG_MAPS), ("wrist", "ph_wr", WR_MAPS)):
            arr = D.z[key][e].astype(np.float32)  # (n, 4, 10, M, 256)
            with _Quiet():
                mean = np.nanmean(arr, 0)
            bg = mean_frame(D, e, cam)
            for part, idx in (("groups", range(len(GROUPS))), ("heads", range(len(GROUPS), len(names)))):
                idx = list(idx)
                fig, axs = plt.subplots(4, len(idx) * 3, figsize=(len(idx) * 3 * 1.5, 4 * 1.6))
                for pi, pname in enumerate(PHASES + ["all calls"]):
                    for ii, i in enumerate(idx):
                        for kk, k in enumerate(EX_STEPS):
                            ax = axs[pi, ii * 3 + kk]
                            m = mean[pi, k, i]
                            ax.grid(False)
                            ax.set_xticks([])
                            ax.set_yticks([])
                            if not np.isfinite(m).all():
                                ax.axis("off")
                                continue
                            ax.imshow(_overlay(bg, m.reshape(P, P)))
                            ax.set_title(f"{names[i]} s{k} {m.sum() * 100:.0f}%", fontsize=6, pad=2)
                            if ii == 0 and kk == 0:
                                ax.set_ylabel(pname, fontsize=7)
                fig.suptitle(f"{s} train10, {cam}: mean attention map per phase at steps 0 / 4 / 9 over the mean first "
                             "frame of the suite (colour per tile; % = attention on this camera)", fontsize=8)  # fmt: skip
                save(fig, FIG / s / f"3_phase_mean_{cam}_{part}.png")
        # wrist finger band
        fig, axs = plt.subplots(1, len(WR_MAPS), figsize=(2.6 * len(WR_MAPS), 2.8), sharey=True)
        for c_, mname in enumerate(WR_MAPS):
            ax = axs[c_]
            for k, p in enumerate(PHASES):
                x = D.ep_avg(D.z["wr_fing"][:, :, c_] * 100, cm & (ph == k))[e]
                x = x[~np.isnan(x).any(1)]
                if len(x):
                    m = band(ax, STEPS, x, PHASE_COLOR[p], p)
                    n3.setdefault("wrist_finger", {}).setdefault(s, {})[f"{mname}|{p}"] = [
                        round(float(m[0]), 1),
                        round(float(m[-1]), 1),
                    ]
            ax.axhline(48 / 256 * 100, color=INK2, lw=0.8, ls=":")
            ax.set_title(mname)
            step_axis(ax, labels=False)
        axs[0].legend(fontsize=7)
        axs[0].set_ylabel("% of wrist attention\nin the finger band")
        fig.suptitle(
            f"{s} train10: wrist attention on the gripper-finger band (bottom 3 patch rows; dotted = area 18.75 %)"
        )
        save(fig, FIG / s / "3_wrist_finger.png")
    # compare suites: gripper vs object / destination enrichment ratio per step (all-L and L4H0, L8H7)
    fig, axs = plt.subplots(2, 4, figsize=(14, 5.8))
    for r_, ((sname, smask), regs) in enumerate(zip(sit.items(), sit_regions, strict=True)):
        for c_, mname in enumerate(["all L", "L0–5", "L4H0", "L8H7"]):
            ax = axs[r_, c_]
            mi = AG_MAPS.index(mname)
            for s in SUITES:
                e = D.eps(s)
                cm = D.calls_of(e)
                a = D.ep_avg(enr[:, :, mi, ["gripper", "object", "destination"].index(regs[1])], cm & smask)[
                    e
                ]
                b = D.ep_avg(enr[:, :, mi, 0], cm & smask)[e]
                ok = ~(np.isnan(a).any(1) | np.isnan(b).any(1))
                if ok.sum() > 1:
                    m = band(ax, STEPS, np.log2(a[ok] / b[ok]), SUITE_COLOR[s], f"{s} (n={ok.sum()})")
                    n3.setdefault("log2_ratio", {})[f"{s}|{sname.split(' (')[0]}|{mname}"] = [
                        round(float(m[0]), 2),
                        round(float(m[-1]), 2),
                    ]
            ax.axhline(0, color=INK2, lw=0.8)
            ax.set_title(
                f"{mname}: log2({regs[1]} / gripper)" if r_ == 0 else f"{mname}: log2({regs[1]} / gripper)"
            )
            step_axis(ax, labels=False)
            if c_ == 0:
                ax.set_ylabel(sname.replace(" (", "\n("), fontsize=8)
        axs[r_, 0].legend(fontsize=7)
    fig.supxlabel("denoising step (0 = noisiest, t = 1 … 9 = last, t = 0.1; t = 1 − step/10)")
    fig.suptitle("Does the agentview attention sit more on the target than on the gripper? log2 of the enrichment ratio "
                 "(> 0: more on the object / destination); per episode, mean ± 95 % CI", fontsize=9)  # fmt: skip
    save(fig, FIG / "compare" / "3_target_vs_gripper.png")
    NUM["3_image"] = n3


def mean_frame(D: Data, e: np.ndarray, cam: str) -> np.ndarray:
    fr = []
    for i in e[:: max(1, len(e) // 40)]:
        with np.load(D.rows[i]["obs_path"]) as o:
            fr.append(o["image" if cam == "agentview" else "image2"][0].astype(np.float32))
    return np.mean(fr, 0).astype(np.uint8)


# ------------------------------------------------------------------------------------------- 4 action decided


def fig4(D: Data) -> None:
    n4: dict[str, Any] = {}
    xd, xs, ph = D.z["xd"], D.z["xs"], D.z["phase"]
    dec = D.decided[TAU]
    # 4a distance curves by phase, per suite
    for s in SUITES:
        e = D.eps(s)
        cm = D.calls_of(e)
        fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
        for c_, comp in enumerate(COMP):
            ax = axs[c_]
            for k, p in enumerate(PHASES + ["all calls"]):
                mask = cm & (ph == k) if k < 3 else cm
                x = D.ep_avg(xd[:, :, c_], mask)[e]
                x = x[~np.isnan(x).any(1)]
                if len(x):
                    band(ax, STEPS, x, PHASE_COLOR[p], f"{p} (n={len(x)})", ls="-" if k < 3 else "--")
            for tau in TAUS:
                ax.axhline(tau, color=INK2, lw=0.7, ls=":")
            ax.set_title(f"{comp}")
            step_axis(ax)
        axs[0].set_ylabel("RMS distance of x̂(step) to the final\naction (dataset std), executed 10 actions")
        axs[0].legend(fontsize=7)
        fig.suptitle(f"{s} train10: how far the clean-action estimate x̂ = x_t − t·v at each step is from the final action "
                     f"(dotted: thresholds {TAUS}); mean over episodes of the call mean, 95 % CI", fontsize=9)  # fmt: skip
        save(fig, FIG / s / "4_xhat_distance.png")
    # 4b decided step distribution: suites and phases
    fig, axs = plt.subplots(len(TAUS), 3, figsize=(13, 8), sharex=True)
    tab = []
    for ti, tau in enumerate(TAUS):
        d = D.decided[tau]
        for c_, comp in enumerate(COMP):
            ax = axs[ti, c_]
            for si, s in enumerate(SUITES):
                cm = D.calls_of(D.eps(s))
                h = np.bincount(d[cm, c_], minlength=NS) / cm.sum() * 100
                ax.bar(STEPS + (si - 1.5) * 0.2, h, width=0.2, color=SUITE_COLOR[s], label=s)
                for k, p in enumerate(PHASES + ["all calls"]):
                    mask = cm & (ph == k) if k < 3 else cm
                    if mask.sum():
                        de = D.ep_avg(d[:, c_].astype(float), mask)[D.eps(s)]
                        de = de[~np.isnan(de)]
                        m, lo, hi = ci95(de)
                        tab.append({"tau": tau, "component": comp, "suite": s, "phase": p, "n_calls": int(mask.sum()),
                                    "n_ep": len(de), "mean_decided_step": round(float(m), 2), "ci_lo": round(float(lo), 2),
                                    "ci_hi": round(float(hi), 2), "frac_decided_at_step0": round(float((d[mask, c_] == 0).mean()), 3)})  # fmt: skip
            ax.set_title(f"{comp}, τ = {tau}")
            step_axis(ax, labels=ti == len(TAUS) - 1)
            if c_ == 0:
                ax.set_ylabel("% of calls")
    axs[0, 0].legend(fontsize=7)
    fig.suptitle("Decided step = first step from which x̂ stays within τ (dataset std) of the final action; "
                 "% of calls per step, by suite (train10)", fontsize=9)  # fmt: skip
    save(fig, FIG / "compare" / "4_decided_step_hist.png")
    with open(TAB / "decided_step.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(tab[0]))
        w.writeheader()
        w.writerows(tab)
    n4["decided_step_mean"] = {f"{r['suite']}|{r['phase']}|{r['component']}": [r["mean_decided_step"], r["ci_lo"], r["ci_hi"], r["frac_decided_at_step0"]]
                               for r in tab if r["tau"] == TAU}  # fmt: skip
    # 4c attention by decided-step bin (translation), per suite
    bins = [(0, 2, "decided at step 0–2"), (3, 5, "3–5"), (6, 7, "6–7"), (8, 9, "8–9")]
    bcol = [CAT[0], CAT[2], CAT[3], CAT[7]]
    ser = D.z["ser"]
    for s in SUITES:
        e = D.eps(s)
        cm = D.calls_of(e)
        fig, axs = plt.subplots(4, 4, figsize=(14, 10))
        for r_, t in enumerate(["agentview", "wrist", "state", "action"]):
            for c_, si in enumerate([3, 0, 1, 2]):
                ax = axs[r_, c_]
                for (lo, hi, lab), col in zip(bins, bcol, strict=True):
                    mask = cm & (dec[:, 0] >= lo) & (dec[:, 0] <= hi)
                    x = D.ep_avg(ser[:, :, si, TYPES.index(t)] * 100, mask)[e]
                    x = x[~np.isnan(x).any(1)]
                    if len(x) > 1:
                        band(ax, STEPS, x, col, f"{lab} ({mask.sum()} calls)")
                step_axis(ax, labels=r_ == 3)
                if r_ == 0:
                    ax.set_title(ser_title(si))
                if c_ == 0:
                    ax.set_ylabel(f"{t} (%)")
        axs[0, 0].legend(fontsize=6)
        fig.suptitle(f"{s} train10: attention per step for calls grouped by when the translation is decided (τ = {TAU})",
                     fontsize=10)  # fmt: skip
        save(fig, FIG / s / "4_attention_by_decided_step.png")
    # 4d residual attention change aligned on the decided step (all suites, train10)
    rel = np.arange(-4, 5)
    n4["aligned"] = {}
    cfgs = [("", [(3, "agentview"), (3, "wrist"), (3, "state"), (3, "action")]),
            ("_key_heads", [(SERIES.index("L8H7"), "agentview"), (SERIES.index("L4H0"), "agentview"),
                            (SERIES.index("L6H2"), "state"), (SERIES.index("L13H3"), "wrist")])]  # fmt: skip
    for suffix, cols in cfgs:
        fig, axs = plt.subplots(len(COMP), 4, figsize=(14, 9), sharex=True)
        for c_, comp in enumerate(COMP):
            d = dec[:, c_]
            for col_i, (si, t) in enumerate(cols):
                ax = axs[c_, col_i]
                j = TYPES.index(t)
                for s in SUITES:
                    e = D.eps(s)
                    cm = D.calls_of(e)
                    x = ser[:, :, si, j] * 100
                    dx = np.full_like(x, np.nan)
                    dx[:, 1:] = x[:, 1:] - x[:, :-1]  # change into step k
                    ok = cm & (d >= 1) & (d <= 8)
                    with _Quiet():
                        base = np.nanmean(dx[ok], 0)  # generic step profile of the same calls
                    res = dx - base
                    al = np.full((len(x), len(rel)), np.nan)
                    for ri, r0 in enumerate(rel):
                        k = d + r0
                        v = (k >= 1) & (k < NS) & ok
                        al[v, ri] = res[np.where(v)[0], k[v]]
                    pe = D.ep_avg(al, ok)[e]
                    pe = pe[~np.isnan(pe).all(1)]
                    with _Quiet():
                        m = np.nanmean(pe, 0)
                        se = np.nanstd(pe, 0) / np.sqrt(np.sum(~np.isnan(pe), 0))
                    ax.fill_between(rel, m - 1.96 * se, m + 1.96 * se, color=SUITE_COLOR[s], alpha=0.15, lw=0)
                    ax.plot(rel, m, color=SUITE_COLOR[s], label=f"{s} ({ok.sum()} calls)", marker="o", ms=3)
                    n4["aligned"][f"{s}|{comp}|{SERIES[si]}|{t}"] = {
                        int(r0): round(float(v_), 3) for r0, v_ in zip(rel, m, strict=True)
                    }
                    # mean step-to-step change of this series, for scale
                    n4.setdefault("mean_abs_change_per_step", {})[f"{s}|{SERIES[si]}|{t}"] = round(
                        float(np.nanmean(np.abs(dx[cm]))), 3
                    )
                ax.axvline(0, color=INK2, lw=0.8, ls=":")
                ax.axhline(0, color=INK2, lw=0.8)
                if c_ == 0:
                    ax.set_title(f"{t} ({ser_title(si)})")
                if col_i == 0:
                    ax.set_ylabel(f"{comp}\nextra change into step (pp)")
                if c_ == len(COMP) - 1:
                    ax.set_xlabel("step − decided step")
            axs[c_, 0].legend(fontsize=6)
        fig.suptitle(f"Is there an extra attention change at the step where the action is decided (τ = {TAU})? Change of "
                   "the share into each step minus the average change into that step (same calls), aligned on the "
                   "decided step (0 = decided step; calls decided at steps 1–8); mean ± 1.96 SE over episodes", fontsize=9)  # fmt: skip
        save(fig, FIG / "compare" / f"4_attention_aligned_on_decided{suffix}.png")
    # correlation: per call, decided step (translation) vs share at step k (agentview, state), within suite
    corr = {}
    for s in SUITES:
        cm = D.calls_of(D.eps(s))
        for t in ("agentview", "wrist", "state", "action"):
            j = TYPES.index(t)
            corr[f"{s}|{t}"] = [
                round(float(np.corrcoef(dec[cm, 0], ser[cm, k, 3, j])[0, 1]), 3) for k in (0, 4, 9)
            ]
    n4["corr_decided_translation_vs_share_step0_4_9"] = corr
    # 4e cand31 outcome
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for c_, comp in enumerate(COMP):
        ax = axs[c_]
        for o in OUTC:
            e = D.eps("goal", "train10", "success") if o == "train10" else D.eps("goal", "cand31", o)
            x = D.ep_avg(xd[:, :, c_], D.calls_of(e))[e]
            band(ax, STEPS, x, OUTC_COLOR[o], f"{o} (n={len(e)})")
            de = D.ep_avg(dec[:, c_].astype(float), D.calls_of(e))[e]
            m, lo, hi = ci95(de)
            n4.setdefault("outcome_decided_step", {})[f"{o}|{comp}"] = [
                round(float(m), 2),
                round(float(lo), 2),
                round(float(hi), 2),
            ]
            n4.setdefault("outcome_xd_step0", {})[f"{o}|{comp}"] = round(float(np.mean(x[:, 0])), 4)
        ax.set_title(comp)
        step_axis(ax)
    axs[0].legend(fontsize=7)
    axs[0].set_ylabel("RMS distance of x̂ to the final action")
    fig.suptitle(
        "Goal cand31 by outcome vs train10 successes: distance of x̂(step) to the final action", fontsize=9
    )
    save(fig, FIG / "goal" / "4_outcome_xhat_distance.png")
    # suite compare of distance curves
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for c_, comp in enumerate(COMP):
        for s in SUITES:
            e = D.eps(s)
            band(axs[c_], STEPS, D.ep_avg(xd[:, :, c_], D.calls_of(e))[e], SUITE_COLOR[s], s)
            n4.setdefault("xd_mean_by_step", {})[f"{s}|{comp}"] = [
                round(float(v), 4) for v in D.ep_avg(xd[:, :, c_], D.calls_of(e))[e].mean(0)
            ]
            n4.setdefault("step_change_by_step", {})[f"{s}|{comp}"] = [
                round(float(v), 4) for v in np.nanmean(D.ep_avg(xs[:, :, c_], D.calls_of(e))[e], 0)
            ]
        axs[c_].set_title(comp)
        step_axis(axs[c_])
    axs[0].legend(fontsize=7)
    axs[0].set_ylabel("RMS distance of x̂ to the final action")
    fig.suptitle("Suites compared (train10): distance of x̂(step) to the final action", fontsize=9)
    save(fig, FIG / "compare" / "4_xhat_distance_suites.png")
    NUM["4_decided"] = n4


# ------------------------------------------------------------------------------------------- consistency with earlier figures


def earlier(D: Data) -> None:
    """libero_goal_composition 5_analysis §2 (Goal train10 + cand31, head mean): L4 agentview 28→11, wrist 25→6,
    state 13.5→3.2, action 5→63 %; instruction 4.2→3.4 %."""
    e = np.where(D.suite == "goal")[0]
    em = D.z["ep_mean"][e]  # Goal: every episode has 30 calls, so the episode mean = the call mean
    L4 = em[:, :, 4].mean(2).mean(0) * 100  # (10, 7)
    allL = em.mean((2, 3)).mean(0) * 100
    res = {f"L4_{t}": [round(float(L4[0, TYPES.index(t)]), 1), round(float(L4[-1, TYPES.index(t)]), 1)]
           for t in ("agentview", "wrist", "state", "action", "instruction")}  # fmt: skip
    res.update({f"allL_{t}": [round(float(allL[0, TYPES.index(t)]), 1), round(float(allL[-1, TYPES.index(t)]), 1)]
                for t in ("instruction", "action")})  # fmt: skip
    res["L16_instruction"] = [
        round(float(em[:, 0, 16, :, 3].mean() * 100), 1),
        round(float(em[:, -1, 16, :, 3].mean() * 100), 1),
    ]
    res["earlier_reported"] = {"L4_agentview": [28, 11], "L4_wrist": [25, 6], "L4_state": [13.5, 3.2], "L4_action": [5, 63],
                               "instruction": [4.2, 3.4], "allL_action": [27, 44]}  # fmt: skip
    res["episodes"] = len(e)
    NUM["0_earlier_check"] = res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="0,1,2,3,4")
    ap.add_argument("--agg", default="agg.npz")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    D = Data(a.agg)
    global SUITES
    SUITES = [s for s in SUITES if len(D.eps(s))]
    TAB.mkdir(parents=True, exist_ok=True)
    only = a.only.split(",")
    numf = OUT / "numbers.json"
    if numf.exists():
        NUM.update(json.loads(numf.read_text()))
    NUM["step_t"] = {str(k): round(STEP_T[k], 2) for k in range(NS)}
    NUM["counts"] = {f"{s}|{g}|{o}": int(((D.suite == s) & (D.group == g) & (D.out3 == o)).sum())
                     for s in SUITES for g in ("train10", "cand31") for o in set(D.out3) if ((D.suite == s) & (D.group == g) & (D.out3 == o)).any()}  # fmt: skip
    for k, fn in (("0", earlier), ("1", fig1), ("2", fig2), ("4", fig4)):
        if k in only:
            fn(D)
            print("done", k, flush=True)
    if "3" in only:
        fig3(D, a.workers)
        print("done 3", flush=True)
    numf.write_text(json.dumps(NUM, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
