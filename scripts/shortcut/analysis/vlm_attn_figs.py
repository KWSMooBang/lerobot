"""T035 basic analysis of the VLM prefix self-attention (CPU, ≤ 8 workers). Run with the matplotlib venv ($PV).

  aggregate  every ep/*.npz → <BIG>/seg_headmean_all.npz (① head mean per call, all episodes) and
             <SMALL>/agg.npz (layer means overall / by set / by group, per-head means, event-aligned curves)
  figs       figures in <SMALL>/figures/ + <SMALL>/headline.json
  suite      T046: the figures split by libero3 suite (Spatial / Object / Long) + a comparison with Goal train
             → <SMALL>/figures/by_suite/{spatial,object,long,compare}/ (+ compare/numbers.json)

Quantities (head mean of ①, 6 segments 0 agentview, 1 wrist, 2 BOS, 3 task, 4 state, 5 template):
  img→instr  attention of an image-patch query to all instruction tokens, mean over the 512 patches
             = (A[0,3] + A[1,3]) / 2  (both cameras have 256 patches)
  instr→img  attention of an instruction-token query to all 512 patches, mean over instruction tokens
             = A[3,0] + A[3,1]
  BOS share  attention to BOS averaged over all valid query tokens (token-weighted over the 6 query segments)
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

SMALL = Path("/outputs/VLA-shortcut-exps/vlm_attn")
BIG = Path("/data0/woosung/datasets/VLA-shortcut-exps/vlm_attn")
SEGS = ["agentview", "wrist", "BOS", "instr", "state", "template"]
NL = 18
WIN = 8  # event-aligned window: calls −WIN … +WIN


def manifest() -> list[dict[str, str]]:
    with open(SMALL / "manifest.csv", newline="") as f:
        return list(csv.DictReader(f))


def group(r: dict[str, str]) -> str:
    """Display group: libero3 by suite, Goal by pool, basket sets, LIBERO-90."""
    if r["set"] == "libero3":
        return {"spatial": "Spatial", "object": "Object", "long": "Long"}[r["condition"]]
    if r["set"] == "goal":
        return {"train": "Goal train", "cand_new": "Goal cand-NEW", "cand_fallback": "Goal cand-FALLBACK",
                "cand_other": "Goal cand-other"}[r["goal_pool"]]  # fmt: skip
    return {"basket_a100": "basket A100", "basket_far": "basket far (4090)", "libero90": "LIBERO-90"}[
        r["set"]
    ]


GROUPS = ["Spatial", "Object", "Long", "Goal train", "Goal cand-NEW", "Goal cand-FALLBACK", "Goal cand-other",
          "basket A100", "basket far (4090)", "LIBERO-90"]  # fmt: skip
SETS = ["libero3", "goal", "basket_a100", "basket_far", "libero90"]


def derived(A: np.ndarray, ntok: np.ndarray) -> dict[str, np.ndarray]:  # noqa: N803
    """A: (..., 6, 6) head-mean ① → img→instr, instr→img, img→BOS, instr→instr (ntok unused, kept for callers)."""
    return {
        "img2instr": (A[..., 0, 3] + A[..., 1, 3]) / 2,
        "instr2img": A[..., 3, 0] + A[..., 3, 1],
        "img2bos": (A[..., 0, 2] + A[..., 1, 2]) / 2,
        "instr2instr": A[..., 3, 3],
    }


def _load(r: dict[str, str]) -> dict[str, Any]:
    with np.load(BIG / r["path"]) as z:
        sa = z["seg_attn"]  # (C, 18, 8, 6, 6)
        ntok = z["seg_ntok"].astype(np.float64)
    return {"hm": sa.mean(2), "head": sa.mean(0), "ntok": ntok}


def cmd_aggregate(a: argparse.Namespace) -> None:
    rows = manifest()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_load, rows, chunksize=8))
    hm_all = np.concatenate([x["hm"] for x in res]).astype(np.float32)  # (calls, 18, 6, 6)
    ntok_all = np.concatenate([x["ntok"] for x in res]).astype(np.int16)
    ep_idx = np.concatenate([np.full(len(x["hm"]), i, np.int32) for i, x in enumerate(res)])
    call = np.concatenate([np.arange(len(x["hm"]), dtype=np.int16) for x in res])
    np.savez(BIG / "seg_headmean_all.npz", seg_attn_headmean=hm_all, seg_ntok=ntok_all, ep_index=ep_idx, call=call,
             episode=np.asarray([r["path"] for r in rows]))  # fmt: skip
    agg: dict[str, np.ndarray] = {}
    # call-weighted layer means (every call counts once)
    agg["mean/all"] = hm_all.mean(0)
    for s in SETS:
        m = np.isin(ep_idx, [i for i, r in enumerate(rows) if r["set"] == s])
        agg[f"mean/set/{s}"] = hm_all[m].mean(0)
    for g in GROUPS:
        ids = [i for i, r in enumerate(rows) if group(r) == g]
        agg[f"mean/group/{g}"] = hm_all[np.isin(ep_idx, ids)].mean(0)
        agg[f"head/group/{g}"] = np.mean([res[i]["head"] for i in ids], 0)  # (18, 8, 6, 6)
    agg["head/all"] = np.mean([x["head"] for x in res], 0)
    # BOS share token-weighted, per call → mean per layer
    w = ntok_all / ntok_all.sum(-1, keepdims=True)
    bos = (w[:, None, :] * hm_all[..., 2]).sum(-1)  # (calls, 18)
    agg["bos_share/all"] = bos.mean(0)
    for g in GROUPS:
        ids = [i for i, r in enumerate(rows) if group(r) == g]
        agg[f"bos_share/group/{g}"] = bos[np.isin(ep_idx, ids)].mean(0)
    # time courses: per group, by call index (absolute) and aligned to grasp / release
    for g in GROUPS:
        ids = [i for i, r in enumerate(rows) if group(r) == g]
        C = max(len(res[i]["hm"]) for i in ids)  # noqa: N806
        for q in ("img2instr", "instr2img"):
            acc = np.zeros((C, NL))
            n = np.zeros(C)
            for i in ids:
                d = derived(res[i]["hm"], res[i]["ntok"])[q]
                acc[: len(d)] += d
                n[: len(d)] += 1
            agg[f"time/{q}/{g}"] = acc / n[:, None].clip(min=1)
            agg[f"time_n/{g}"] = n
            for ev in ("grasp_call", "release_call"):
                acc = np.zeros((2 * WIN + 1, NL))
                n = np.zeros(2 * WIN + 1)
                for i in ids:
                    if not rows[i][ev]:
                        continue
                    e = int(float(rows[i][ev]))
                    d = derived(res[i]["hm"], res[i]["ntok"])[q]
                    for k in range(-WIN, WIN + 1):
                        if 0 <= e + k < len(d):
                            acc[k + WIN] += d[e + k]
                            n[k + WIN] += 1
                agg[f"ev/{ev}/{q}/{g}"] = acc / n[:, None].clip(min=1)
                agg[f"ev_n/{ev}/{g}"] = n
    np.savez(SMALL / "agg.npz", **agg)
    print(f"aggregate: {len(rows)} episodes, {len(hm_all)} calls → {SMALL / 'agg.npz'}")


# ----------------------------------------------------------------------------------------------- figures


def heat_grid(plt: Any, A: np.ndarray, title: str, path: Path) -> None:  # noqa: N803
    """18-layer grid of 6 × 6 segment heatmaps (fixed 0–1 colour scale)."""
    fig, axs = plt.subplots(3, 6, figsize=(21, 11), gridspec_kw={"wspace": 0.45, "hspace": 0.5})
    for li, ax in enumerate(axs.flat):
        im = ax.imshow(A[li], vmin=0, vmax=1, cmap="viridis")
        for i in range(6):
            for j in range(6):
                v = A[li, i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if v < 0.55 else "black",
                        fontweight="bold" if (i, j) in ((0, 3), (1, 3), (3, 0), (3, 1)) else "normal")  # fmt: skip
        for i, j in ((0, 3), (1, 3), (3, 0), (3, 1)):
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="red", lw=1.2))
        ax.set_title(f"layer {li}", fontsize=9)
        ax.set_xticks(range(6), SEGS, rotation=60, fontsize=6.5)
        ax.set_yticks(range(6), SEGS, fontsize=6.5)
    fig.colorbar(im, ax=axs, shrink=0.6, label="attention share (row sums to 1)")
    fig.suptitle(
        title + "\nrow = query segment, column = key segment; head mean; red = image↔instruction", fontsize=11
    )
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def cmd_figs(a: argparse.Namespace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fd = SMALL / "figures"
    fd.mkdir(parents=True, exist_ok=True)
    g = dict(np.load(SMALL / "agg.npz"))
    head: dict[str, Any] = {}

    # 1. mean ① per layer, overall and by set
    heat_grid(
        plt,
        g["mean/all"],
        "VLM self-attention ①, all 1,560 episodes (mean over all calls)",
        fd / "1_seg_heatmap_all.png",
    )
    for s in SETS:
        heat_grid(
            plt, g[f"mean/set/{s}"], f"VLM self-attention ①, set {s}", fd / f"1_seg_heatmap_set_{s}.png"
        )

    # 2. layer profiles: img→instr, instr→img, BOS share, by group
    cols = plt.cm.tab10(np.linspace(0, 1, 10))
    fig, axs = plt.subplots(1, 4, figsize=(21, 4.6))
    L = np.arange(NL)  # noqa: N806
    for k, gr in enumerate(GROUPS):
        A = g[f"mean/group/{gr}"]  # noqa: N806
        d = derived(A, np.ones(6))
        axs[0].plot(L, d["img2instr"], "-o", ms=3, color=cols[k], label=gr)
        axs[1].plot(L, d["instr2img"], "-o", ms=3, color=cols[k])
        axs[2].plot(L, g[f"bos_share/group/{gr}"], "-o", ms=3, color=cols[k])
        axs[3].plot(L, d["img2bos"], "-o", ms=3, color=cols[k])
    for ax, t in zip(axs, ("image patch → instruction (share)", "instruction → image patches (share)",
                           "BOS share (all valid queries, token-weighted)", "image patch → BOS (share)"), strict=True):  # fmt: skip
        ax.set_title(t, fontsize=10)
        ax.set_xlabel("VLM layer")
        ax.set_xticks(L[::2])
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7)
    fig.suptitle("Layer profile of VLM self-attention (head mean, mean over calls)")
    fig.savefig(fd / "2_layer_profile.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    # 2b. per head: img→instr and instr→img, layer × head (all episodes)
    H = g["head/all"]  # noqa: N806
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (t, M) in zip(axs, (("image → instruction", (H[..., 0, 3] + H[..., 1, 3]) / 2),
                                ("instruction → image", H[..., 3, 0] + H[..., 3, 1]),
                                ("image → BOS", (H[..., 0, 2] + H[..., 1, 2]) / 2)), strict=True):  # fmt: skip
        im = ax.imshow(M, aspect="auto", cmap="magma")
        ax.set_title(t)
        ax.set_xlabel("head")
        ax.set_ylabel("layer")
        fig.colorbar(im, ax=ax)
    fig.suptitle("① per head (all episodes, mean over calls)")
    fig.savefig(fd / "2b_per_head.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    # 3. over time: layer × call heatmaps (absolute call) and event-aligned lines
    tgroups = ["Spatial", "Object", "Long", "Goal train", "Goal cand-NEW", "Goal cand-FALLBACK", "basket A100",
               "basket far (4090)", "LIBERO-90"]  # fmt: skip
    for q, qt in (("img2instr", "image → instruction"), ("instr2img", "instruction → image")):
        fig, axs = plt.subplots(3, 3, figsize=(18, 13), gridspec_kw={"hspace": 0.4})
        vmax = max(np.percentile(g[f"time/{q}/{gr}"], 99) for gr in tgroups)
        for ax, gr in zip(axs.flat, tgroups, strict=True):
            M = g[f"time/{q}/{gr}"]  # noqa: N806
            n = g[f"time_n/{gr}"]
            im = ax.imshow(M.T, aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=vmax)
            ax.set_title(f"{gr} (n ep = {int(n[0])})", fontsize=10)
            ax.set_xlabel("call (env step = 10·call)")
            ax.set_ylabel("layer")
        fig.colorbar(im, ax=axs, shrink=0.6, label=qt)
        fig.suptitle(f"{qt} attention by layer and call (head mean, mean over episodes)")
        fig.savefig(fd / f"3_time_{q}.png", dpi=100, bbox_inches="tight")
        plt.close(fig)
        for ev in ("grasp_call", "release_call"):
            show = (0, 4, 8, 12, 16, 17)
            fig, axs = plt.subplots(1, len(show), figsize=(24, 4.2), sharex=True)
            x = np.arange(-WIN, WIN + 1)
            for k, gr in enumerate(tgroups):
                n = g[f"ev_n/{ev}/{gr}"]
                if n.max() < 5:
                    continue
                M = g[f"ev/{ev}/{q}/{gr}"]  # noqa: N806
                ok = n >= 5
                for ax, li in zip(axs, show, strict=True):
                    ax.plot(x[ok], M[ok, li], "-", color=cols[k], label=f"{gr} ({int(n.max())})")
            for ax, li in zip(axs, show, strict=True):
                ax.axvline(0, color="k", lw=0.8, ls="--")
                ax.set_title(f"layer {li}")
                ax.set_xlabel(f"call − {ev.split('_')[0]} call")
                ax.grid(alpha=0.3)
            axs[0].set_ylabel(qt)
            axs[-1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
            fig.suptitle(f"{qt}, aligned to {ev.split('_')[0]} (T025 events; points with ≥ 5 episodes)")
            fig.savefig(fd / f"3_{q}_aligned_{ev.split('_')[0]}.png", dpi=100, bbox_inches="tight")
            plt.close(fig)

    # headline numbers
    A = g["mean/all"]  # noqa: N806
    d = derived(A, np.ones(6))
    head["img2instr_by_layer"] = [round(float(v), 4) for v in d["img2instr"]]
    head["instr2img_by_layer"] = [round(float(v), 4) for v in d["instr2img"]]
    head["bos_share_by_layer"] = [round(float(v), 4) for v in g["bos_share/all"]]
    head["img2bos_by_layer"] = [round(float(v), 4) for v in d["img2bos"]]
    head["img2instr_by_group_layer"] = {gr: [round(float(v), 4) for v in derived(g[f"mean/group/{gr}"], np.ones(6))["img2instr"]]
                                        for gr in GROUPS}  # fmt: skip
    # call-0 vs last-call change, per group, layers 8–14
    head["img2instr_first_vs_last_call_L8_14"] = {
        gr: [round(float(g[f"time/img2instr/{gr}"][0, 8:15].mean()), 4),
             round(float(g[f"time/img2instr/{gr}"][int((g[f"time_n/{gr}"] > 0).sum()) - 1, 8:15].mean()), 4)]
        for gr in GROUPS}  # fmt: skip
    (SMALL / "headline.json").write_text(json.dumps(head, indent=1))
    print(json.dumps(head, indent=1))

    examples_overlay(plt, fd)
    example_full(plt, fd)


OBS_MOVED = ("/outputs/VLA-shortcut-exps/kubectl/", "/outputs/VLA-shortcut-exps/experiments/")


def obs_file(r: dict[str, str]) -> str:
    """Replay-input npz of an episode. The T028 manifest points at kubectl/, since renamed to experiments/."""
    p = r["obs_path"]
    return p if Path(p).exists() else p.replace(*OBS_MOVED)


def examples_overlay(
    plt: Any,
    fd: Path,
    rows: list[dict[str, str]] | None = None,
    specs: tuple[tuple[str, ...], ...] = (("cream", "cheese"), ("stove",), ("bowl",)),
    tasks: tuple[str | None, ...] | None = None,
) -> None:
    """② example: object-noun instruction tokens → agentview patches at layers 0 / 8 / 16 over a few calls.

    rows: candidate episodes (default Goal train); specs: noun-token groups, one figure each; tasks: optional task
    id per spec (else the first task whose instruction contains all nouns). Episodes with a grasp event first.
    """
    if rows is None:
        rows = [r for r in manifest() if r["goal_pool"] == "train"]
    picks = []
    for k, nouns in enumerate(specs):
        want = tasks[k] if tasks else None
        cand = [r for r in rows if all(n in r["instruction"] for n in nouns) and (want is None or r["task"] == want)
                and r["task"] not in [p[0]["task"] for p in picks]]  # fmt: skip
        cand = [r for r in cand if r["grasp_call"]] or cand
        if cand:
            picks.append((cand[0], nouns))
    for r, nouns in picks:
        z = np.load(BIG / r["path"])
        obs = np.load(obs_file(r))
        toks = [str(t) for t in z["instr_tok"]]
        ti = [i for i, t in enumerate(toks) if t.strip("▁") in nouns or any(n in t for n in nouns)]
        C = len(z["t"])  # noqa: N806
        gc = int(float(r["grasp_call"])) if r["grasp_call"] else C // 3
        rc = int(float(r["release_call"])) if r["release_call"] else C - 1
        calls = sorted({0, max(gc - 1, 0), min(rc, C - 1), C - 1})
        layers = (0, 8, 16)
        fig, axs = plt.subplots(len(layers), len(calls), figsize=(3.3 * len(calls), 3.3 * len(layers)))
        for i, li in enumerate(layers):
            for j, c in enumerate(calls):
                ax = axs[i, j]
                m = (
                    z["i2p"][c, li][ti].astype(np.float32).sum(0)[:256].reshape(16, 16)
                )  # summed over the noun tokens
                ax.imshow(obs["image"][c])
                h, w = obs["image"].shape[1:3]
                im = ax.imshow(m, extent=(0, w, h, 0), cmap="inferno", alpha=0.55, interpolation="nearest",
                               vmin=0, vmax=max(float(m.max()), 1e-6))  # fmt: skip
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(f"L{li} call {c}  max {m.max():.3f}\nagentview total {m.sum():.3f}", fontsize=8)
                plt.colorbar(im, ax=ax, fraction=0.046)
        fig.suptitle(f"② {r['task']} '{r['instruction']}' ({r['episode']})\nattention from tokens "
                     f"{[toks[k] for k in ti]} (head mean, summed over these tokens) → agentview patches; "
                     f"{'grasp' if r['grasp_call'] else 'no grasp event; C/3 ='} call {gc}, "
                     f"{'release' if r['release_call'] else 'no release event; last ='} call {rc}", fontsize=9)  # fmt: skip
        fig.savefig(fd / f"4_i2p_overlay_{r['task']}_{'_'.join(nouns)}.png", dpi=100, bbox_inches="tight")
        plt.close(fig)


def example_full(plt: Any, fd: Path, rows: list[dict[str, str]] | None = None) -> None:
    """③ example: the full head-mean matrix of one call (default Goal train episode), every layer, segment bounds."""
    from matplotlib.colors import LogNorm

    if rows is None:
        rows = [r for r in manifest() if r["goal_pool"] == "train"]
    r = next(r for r in rows if r["full"] == "1" and r["grasp_call"])
    z = np.load(BIG / r["full_path"])
    c = int(float(r["grasp_call"]))
    v = z["full_valid"][c]
    seg = z["full_seg"][c][v]
    F = z["full"][c][:, v][:, :, v].astype(np.float32)  # noqa: N806
    bounds = [int(np.nonzero(seg == s)[0][0]) for s in range(6)] + [len(seg)]
    fig, axs = plt.subplots(3, 6, figsize=(24, 12.5))
    for li, ax in enumerate(axs.flat):
        im = ax.imshow(F[li].clip(min=1e-5), norm=LogNorm(1e-5, 1), cmap="magma", interpolation="nearest")
        for b in bounds[1:-1]:
            ax.axhline(b - 0.5, color="cyan", lw=0.4)
            ax.axvline(b - 0.5, color="cyan", lw=0.4)
        ax.set_title(f"layer {li}", fontsize=9)
        mids = [(bounds[s] + bounds[s + 1]) / 2 for s in range(6)]
        ax.set_xticks(mids, ["agent", "wrist", "B", "instr", "st", "tmpl"], fontsize=6, rotation=90)
        ax.set_yticks(mids, ["agent", "wrist", "B", "instr", "st", "tmpl"], fontsize=6)
    fig.colorbar(im, ax=axs, shrink=0.6, label="attention (head mean, log scale)")
    fig.suptitle(f"③ full token × token attention, {r['episode']} ({r['task']}: '{r['instruction']}'), call {c} "
                 f"(grasp); row = query, column = key; {len(seg)} valid tokens", fontsize=11)  # fmt: skip
    fig.savefig(fd / "5_full_matrix_example.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- by suite (T046)

SUITES = {"spatial": "Spatial", "object": "Object", "long": "Long"}
REF = "Goal train"  # LIBERO-Goal train10, the reference in every by-suite figure
SUITE_COL = {"Spatial": "#1f77b4", "Object": "#ff7f0e", "Long": "#2ca02c", REF: "#7f7f7f"}
# ② overlay examples per suite: (task, noun tokens); first episode of that task with a grasp event
OVERLAY = {
    "spatial": (("S1", ("bowl",)), ("S4", ("cookie", "box")), ("S8", ("stove",))),
    "object": (("O2", ("cream", "cheese")), ("O5", ("ketchup",)), ("O10", ("orange", "juice"))),
    "long": (("L3", ("mo", "ka", "pot")), ("L10", ("microwave",)), ("L4", ("bowl",))),
}
NBIN = 10  # normalised-time bins (call / (C − 1))
BANDS = ((1, 5), (6, 11), (12, 17))  # layer bands for the time comparison (layer 0 is ≈0 for img→instr)
PROFILE_Q = (("img2instr", "image patch → instruction (share)"), ("instr2img", "instruction → image patches (share)"),
             ("bos", "BOS share (all valid queries, token-weighted)"), ("img2bos", "image patch → BOS (share)"))  # fmt: skip


def _episode_stats(rows: list[dict[str, str]]) -> dict[str, Any]:
    """Per-episode call-mean layer profiles and normalised-time curves from seg_headmean_all.npz."""
    z = np.load(BIG / "seg_headmean_all.npz")
    assert [str(e) for e in z["episode"]] == [r["path"] for r in rows], "seg_headmean_all order ≠ manifest"
    hm = z["seg_attn_headmean"]
    ntok = z["seg_ntok"].astype(np.float64)
    ep = z["ep_index"].astype(np.int64)
    call = z["call"].astype(np.int64)
    d = derived(hm, ntok)
    w = ntok / ntok.sum(-1, keepdims=True)
    d["bos"] = (w[:, None, :] * hm[..., 2]).sum(-1)
    n_ep = len(rows)
    C = np.bincount(ep, minlength=n_ep)  # noqa: N806
    b = np.minimum((call / np.maximum(C[ep] - 1, 1) * NBIN).astype(np.int64), NBIN - 1)
    nb = np.zeros((n_ep, NBIN))
    np.add.at(nb, (ep, b), 1)
    out: dict[str, Any] = {"C": C, "instr_ntok": ntok[call == 0, 3]}
    for q, v in d.items():  # v: (calls, 18)
        s = np.zeros((n_ep, NL))
        np.add.at(s, ep, v)
        out[f"prof/{q}"] = s / C[:, None]  # per-episode mean over its calls
        sb = np.zeros((n_ep, NBIN, NL))
        np.add.at(sb, (ep, b), v)
        out[f"tnorm/{q}"] = sb / nb[..., None].clip(min=1)  # per-episode mean per normalised-time bin
    return out


def _ci(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and 95 % normal CI half-width over episodes (axis 0)."""
    return x.mean(0), 1.96 * x.std(0, ddof=1) / np.sqrt(len(x))


def _lim(vals: list[np.ndarray]) -> tuple[float, float]:
    lo, hi = min(float(v.min()) for v in vals), max(float(v.max()) for v in vals)
    pad = 0.05 * (hi - lo)
    return lo - pad, hi + pad


def cmd_suite(a: argparse.Namespace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = SMALL / "figures" / "by_suite"
    g = dict(np.load(SMALL / "agg.npz"))
    rows = manifest()
    st = _episode_stats(rows)
    gid = np.asarray([group(r) for r in rows])
    groups = [*SUITES.values(), REF]
    L = np.arange(NL)  # noqa: N806
    qt = {"img2instr": "image → instruction", "instr2img": "instruction → image"}
    events = ("grasp_call", "release_call")
    show = (0, 4, 8, 12, 16, 17)

    # shared scales so the three suite pages can be compared panel by panel
    prof = {gr: {q: _ci(st[f"prof/{q}"][gid == gr]) for q, _ in PROFILE_Q} for gr in groups}
    prof_lim = {
        q: _lim([prof[gr][q][0] + s * prof[gr][q][1] for gr in groups for s in (-1, 1)]) for q, _ in PROFILE_Q
    }
    head_q = (("image → instruction", lambda h: (h[..., 0, 3] + h[..., 1, 3]) / 2),
              ("instruction → image", lambda h: h[..., 3, 0] + h[..., 3, 1]),
              ("image → BOS", lambda h: (h[..., 0, 2] + h[..., 1, 2]) / 2))  # fmt: skip
    head_lim = {t: max(float(f(g[f"head/group/{gr}"]).max()) for gr in groups) for t, f in head_q}
    tgroups = ["Spatial", "Object", "Long", "Goal train", "Goal cand-NEW", "Goal cand-FALLBACK", "basket A100",
               "basket far (4090)", "LIBERO-90"]  # fmt: skip  # T035's groups → the same colour scale as T035
    time_vmax = {q: max(np.percentile(g[f"time/{q}/{gr}"], 99) for gr in tgroups) for q in qt}
    ev_lim = {(ev, q): [_lim([g[f"ev/{ev}/{q}/{gr}"][g[f"ev_n/{ev}/{gr}"] >= 5, li] for gr in groups
                              if g[f"ev_n/{ev}/{gr}"].max() >= 5]) for li in show]
              for ev in events for q in qt}  # fmt: skip

    for key, gr in SUITES.items():
        fd = root / key
        fd.mkdir(parents=True, exist_ok=True)
        srows = [r for r in rows if group(r) == gr]
        C = int(g[f"time_n/{gr}"].shape[0])  # noqa: N806
        tag = f"{gr} (libero3 train10, {len(srows)} episodes, {C} calls each)"
        # 1 segment × segment per layer
        heat_grid(plt, g[f"mean/group/{gr}"], f"VLM self-attention ①, {tag}", fd / "1_seg_heatmap.png")
        # 2 layer profile: this suite vs Goal train, 95 % CI over episodes
        fig, axs = plt.subplots(1, 4, figsize=(21, 4.6))
        for ax, (q, t) in zip(axs, PROFILE_Q, strict=True):
            for gg, ls in ((gr, "-o"), (REF, "--")):
                m, h = prof[gg][q]
                ax.plot(L, m, ls, ms=3, color=SUITE_COL[gg], label=f"{gg} ({int((gid == gg).sum())} ep)")
                ax.fill_between(L, m - h, m + h, color=SUITE_COL[gg], alpha=0.2, lw=0)
            ax.set_ylim(*prof_lim[q])
            ax.set_title(t, fontsize=10)
            ax.set_xlabel("VLM layer")
            ax.set_xticks(L[::2])
            ax.grid(alpha=0.3)
        axs[0].legend(fontsize=8)
        fig.suptitle(f"Layer profile, {tag} vs {REF} (dashed). Head mean; per episode mean over calls, then over "
                     "episodes; band = 95 % CI over episodes. Same y-axis on the Spatial / Object / Long pages")  # fmt: skip
        fig.savefig(fd / "2_layer_profile.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        # 2b per head
        H = g[f"head/group/{gr}"]  # noqa: N806
        fig, axs = plt.subplots(1, 3, figsize=(15, 5))
        for ax, (t, f) in zip(axs, head_q, strict=True):
            im = ax.imshow(f(H), aspect="auto", cmap="magma", vmin=0, vmax=head_lim[t])
            ax.set_title(t)
            ax.set_xlabel("head")
            ax.set_ylabel("layer")
            fig.colorbar(im, ax=ax)
        fig.suptitle(f"① per head, {tag} (mean over calls). Colour scale fixed per quantity, shared by the three "
                     f"suites and {REF}")  # fmt: skip
        fig.savefig(fd / "2b_per_head.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        # 3 time: layer × call heatmap (T035 colour scale) and event-aligned lines vs Goal train
        for q in qt:
            fig, ax = plt.subplots(figsize=(max(6.0, 0.2 * C + 2.5), 5))
            im = ax.imshow(g[f"time/{q}/{gr}"].T, aspect="auto", origin="lower", cmap="viridis", vmin=0,
                           vmax=time_vmax[q])  # fmt: skip
            ax.set_xlabel("call (env step = 10·call)")
            ax.set_ylabel("layer")
            fig.colorbar(im, ax=ax, label=qt[q])
            ax.set_title(f"{qt[q]} by layer and call, {tag}\nhead mean, mean over episodes; colour scale = T035 "
                         "3_time figure", fontsize=10)  # fmt: skip
            fig.savefig(fd / f"3_time_{q}.png", dpi=100, bbox_inches="tight")
            plt.close(fig)
            for ev in events:
                evn = ev.split("_")[0]
                fig, axs = plt.subplots(1, len(show), figsize=(24, 4.2), sharex=True)
                x = np.arange(-WIN, WIN + 1)
                for gg, ls in ((gr, "-"), (REF, "--")):
                    n = g[f"ev_n/{ev}/{gg}"]
                    ok = n >= 5
                    for ax, li in zip(axs, show, strict=True):
                        ax.plot(x[ok], g[f"ev/{ev}/{q}/{gg}"][ok, li], ls, color=SUITE_COL[gg],
                                label=f"{gg} ({int(n.max())} ep with a {evn})")  # fmt: skip
                for k, (ax, li) in enumerate(zip(axs, show, strict=True)):
                    ax.axvline(0, color="k", lw=0.8, ls="--")
                    ax.set_ylim(*ev_lim[(ev, q)][k])
                    ax.set_title(f"layer {li}")
                    ax.set_xlabel(f"call − {evn} call")
                    ax.grid(alpha=0.3)
                axs[0].set_ylabel(qt[q])
                axs[-1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
                fig.suptitle(f"{qt[q]}, aligned to {evn}, {gr} vs {REF} (T025 events; points with ≥ 5 episodes; "
                             "same y-axis on the three suite pages)")  # fmt: skip
                fig.savefig(fd / f"3_{q}_aligned_{evn}.png", dpi=100, bbox_inches="tight")
                plt.close(fig)
        # 4 ② overlays, 5 ③ example (Spatial and Object only)
        examples_overlay(plt, fd, srows, tuple(n for _, n in OVERLAY[key]), tuple(t for t, _ in OVERLAY[key]))
        if any(r["full"] == "1" for r in srows):
            example_full(plt, fd, srows)
        else:
            (fd / "5_full_matrix_NOT_RECORDED.txt").write_text(
                f"③ (full token × token attention) was not recorded for {gr}: T035 recorded ③ only for Goal train10, "
                "Spatial and Object. So there is no 5_full_matrix_example for this suite.\n"
            )
        print(f"{gr}: figures → {fd}")

    # ------------------------------------------------------------------ comparison: three suites + Goal train
    fd = root / "compare"
    fd.mkdir(parents=True, exist_ok=True)

    def line(
        ax: Any, x: np.ndarray, m: np.ndarray, h: np.ndarray | None, gg: str, label: str | None = None
    ) -> None:
        ax.plot(x, m, "--" if gg == REF else "-o", ms=3, color=SUITE_COL[gg], label=label or gg)
        if h is not None:
            ax.fill_between(x, m - h, m + h, color=SUITE_COL[gg], alpha=0.2, lw=0)

    comp = (("img2instr", "image patch → instruction (share)"), ("bos", "BOS share (all valid queries)"),
            ("instr2img", "instruction → image patches (share)"))  # fmt: skip
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    for ax, (q, t) in zip(axs, comp, strict=True):
        for gg in groups:
            line(
                ax,
                L,
                *prof[gg][q],
                gg,
                f"{gg} ({int((gid == gg).sum())} ep, {int(st['C'][gid == gg][0])} calls)",
            )
        ax.set_title(t, fontsize=11)
        ax.set_xlabel("VLM layer")
        ax.set_xticks(L[::2])
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    fig.suptitle("Spatial / Object / Long vs LIBERO-Goal train10 (dashed): layer profiles. Head mean; per episode "
                 "mean over all its calls, then mean over episodes (band = 95 % CI over episodes)")  # fmt: skip
    fig.savefig(fd / "1_layer_profile_compare.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    # within-episode time on normalised time: x = call / (C − 1) in NBIN bins, layer bands
    tq = (("img2instr", "image → instruction"), ("bos", "BOS share"), ("instr2img", "instruction → image"))
    xb = (np.arange(NBIN) + 0.5) / NBIN
    fig, axs = plt.subplots(len(tq), len(BANDS), figsize=(16, 11), sharex=True)
    for i, (q, t) in enumerate(tq):
        for j, (l0, l1) in enumerate(BANDS):
            ax = axs[i, j]
            for gg in groups:
                line(ax, xb, *_ci(st[f"tnorm/{q}"][gid == gg][:, :, l0 : l1 + 1].mean(-1)), gg)
            ax.set_title(f"{t}, layers {l0}–{l1} mean", fontsize=10)
            ax.grid(alpha=0.3)
            if i == len(tq) - 1:
                ax.set_xlabel("normalised time = call / (C − 1)")
    axs[0, 0].legend(fontsize=8)
    fig.suptitle(f"Within-episode time course on NORMALISED time ({NBIN} bins; C = 52 calls Long, 30 Goal, 28 "
                 "Spatial / Object). Band = 95 % CI over episodes")  # fmt: skip
    fig.savefig(fd / "2_time_normalised_compare.png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    # event-aligned (call units, from agg.npz)
    x = np.arange(-WIN, WIN + 1)
    for ev in events:
        evn = ev.split("_")[0]
        fig, axs = plt.subplots(2, len(BANDS), figsize=(16, 7.5), sharex=True)
        for i, q in enumerate(qt):
            for j, (l0, l1) in enumerate(BANDS):
                ax = axs[i, j]
                for gg in groups:
                    n = g[f"ev_n/{ev}/{gg}"]
                    ok = n >= 5
                    line(ax, x[ok], g[f"ev/{ev}/{q}/{gg}"][ok, l0 : l1 + 1].mean(-1), None, gg,
                         f"{gg} ({int(n.max())} ep)")  # fmt: skip
                ax.axvline(0, color="k", lw=0.8, ls="--")
                ax.set_title(f"{qt[q]}, layers {l0}–{l1} mean", fontsize=10)
                ax.grid(alpha=0.3)
                if i == 1:
                    ax.set_xlabel(f"call − {evn} call  (1 call = 10 env steps)")
        axs[0, 0].legend(fontsize=8)
        fig.suptitle(f"Aligned to the {evn} (T025 events: first {evn} of the episode; points with ≥ 5 episodes). "
                     f"Long has a {evn} event in only {int(g[f'ev_n/{ev}/Long'].max())} of 100 episodes")  # fmt: skip
        fig.savefig(fd / f"3_time_{evn}_aligned_compare.png", dpi=100, bbox_inches="tight")
        plt.close(fig)

    # numbers for the README
    def r4(v: Any) -> Any:
        return [round(float(x), 4) for x in v] if np.ndim(v) else round(float(v), 4)

    num: dict[str, Any] = {}
    for gg in groups:
        m = gid == gg
        num[gg] = {
            "n_ep": int(m.sum()),
            "calls": int(st["C"][m][0]),
            "instr_ntok_mean": r4(st["instr_ntok"][m].mean()),
        }
        for q, _ in PROFILE_Q:
            num[gg][f"{q}_by_layer"] = r4(prof[gg][q][0])
            for l0, l1 in BANDS:
                mm, hh = _ci(st[f"prof/{q}"][m][:, l0 : l1 + 1].mean(-1))
                num[gg][f"{q}_L{l0}_{l1}"] = [r4(mm), r4(hh)]  # mean, 95 % CI half-width
                if q != "img2bos":
                    num[gg][f"{q}_L{l0}_{l1}_tnorm_first_last_bin"] = r4(
                        st[f"tnorm/{q}"][m][:, [0, -1], l0 : l1 + 1].mean((0, 2))
                    )
    (fd / "numbers.json").write_text(json.dumps(num, indent=1, ensure_ascii=False))
    print(
        json.dumps({gg: {k: v for k, v in num[gg].items() if "by_layer" not in k} for gg in groups}, indent=1)
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("aggregate")
    p.add_argument("--workers", type=int, default=8)
    sp.add_parser("figs")
    sp.add_parser("suite", help="T046: Spatial / Object / Long figures + comparison → figures/by_suite/")
    a = ap.parse_args()
    {"aggregate": cmd_aggregate, "figs": cmd_figs, "suite": cmd_suite}[a.cmd](a)


if __name__ == "__main__":
    main()
