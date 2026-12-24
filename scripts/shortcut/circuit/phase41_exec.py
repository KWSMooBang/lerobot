"""Circuit tracing T103 (stage 41): do the high-influence KV cells hold *execution* information better than other
cells? (official pi05_libero, LIBERO-PRO Object position; masking session request "7번", stage 1 = CPU only).

Inputs (no new GPU work): phase40 influence eps (per policy call: action-attention-weighted value of each of the 72
cells at denoising steps 0 / 5 / 9 = what the action expert reads from that cell; per-cell true knockout effect;
base and th05_p2-guided open-loop chunks), phase40 replay frames (object / eef positions per call), and the masking
session's pos-base / pos-th05_p2 step records (gripper, contacts, grasp flags, executed actions per step).

Execution targets per call (object = the object the episode grasps first; the instructed target if none):
  rel_obj    object − eef (3D)                  dist_obj  ‖object − eef‖
  rel_basket basket − eef (3D)                  phase     approach (not grasped yet, > 8 cm) · near (≤ 8 cm) · held · after
  chunk      Σ xyz of the open-loop base chunk  grip      mean gripper command of that chunk
  switch     executed chunk changes gripper sign (pos-base record)
  drop       held now and released within 30 steps without success in the next 20 steps (held calls only)
Probes: ridge on one cell's 256-d read value (step 9), λ by inner grouped CV; outer 5-fold CV grouped by layout
(task × level). "within" = continuous targets and features demeaned per episode (only the time course inside an
episode: no layout information left). Per cell (72) and per fixed cell group (4 cells each); influence ↔ decodability
across cells (Spearman). Per frame type (succ / fail_target / fail_none / fail_other).
Guidance (open-loop, same frames): Δ = guided − base chunk vs the execution variables, by phase.
Closed-loop records: pos-base vs pos-th05_p2, same 250 episodes: grasp onsets, drops, timing, height at closing.

Usage: python phase41_exec.py build | content | probe [--feats content|read] | guidance | closed   (sc-layout venv, CPU)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

P40 = Path("/outputs/VLA-MI/circuit_tracing/phase40_influence")
RUNS = Path("/outputs/VLA-activation-masking-train/kvmask/guide/pro/runs")
OUT = Path("/outputs/VLA-MI/circuit_tracing/phase41_exec")
REGIONS = ("cam1", "cam2", "instr", "textrest")
NEAR = 0.08
CELL = [f"{r}_L{L}" for L in range(18) for r in REGIONS]  # index = 4 L + r


def held_series(grasped: np.ndarray) -> np.ndarray:
    return np.array([bool(g) for g in grasped.tolist()])


def build(args: argparse.Namespace) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, feats, share, gt = [], [], [], []
    base_eps = {(r["task_id"], r["level"], r["init_idx"]): r for r in
                map(json.loads, (RUNS / "pos-base/jobs/pro-obj-position/episodes.jsonl").read_text().splitlines())}
    for p in sorted((P40 / "influence" / "eps").glob("pro_*.npz")):
        with np.load(p) as z:
            d = {k: z[k] for k in ("meta", "t", "a_base", "a_guided", "feat_av", "share", "gt_step", "th_sel")}
        m = json.loads(str(d["meta"]))
        with np.load(m["wire"]) as z:
            fr = {k: z[k] for k in ("obj_names", "obj_pos", "t", "eef_pos", "state")}
        r = base_eps[(m["task"], m["level"], m["init"])]
        with np.load(RUNS / "pos-base/jobs/pro-obj-position" / r["steps_file"]) as z:
            stp = {k: z[k] for k in z.files}
        held = held_series(stp["grasped"])
        names = fr["obj_names"].tolist()
        obj = m["grasp_obj"] or m["target"]
        oi, bi = names.index(obj), next(i for i, n in enumerate(names) if n.startswith("basket"))
        g_t = m["grasp_t"] or 10**9
        t_succ = r.get("t_orig") if r["success"] else None
        acts = stp["action"]
        tmap = {int(t): i for i, t in enumerate(fr["t"].tolist())}
        for i, t in enumerate(d["t"].tolist()):
            j = tmap[int(t)]
            eef, op = fr["eef_pos"][j], fr["obj_pos"][j]
            h = bool(held[t - 1]) if t > 0 else False
            dist = float(np.linalg.norm(op[oi] - eef))
            phase = "held" if h else ("after" if t >= g_t else ("near" if dist <= NEAR else "approach"))
            drop = np.nan
            if h:
                rel = next((s for s in range(t, min(t + 30, len(held))) if not held[s]), None)
                drop = float(rel is not None and (t_succ is None or t_succ > rel + 20))
            ex = acts[t: t + 10]
            sw = float(len(ex) > 1 and (np.sign(ex[:, 6]) != np.sign(ex[0, 6])).any())
            ab, ag = d["a_base"][i], d["a_guided"][i]
            rows.append(dict(ep=p.stem, layout=f"{m['task']}_{m['level']}", label=m["label"], task=m["task"],
                             level=m["level"], init=m["init"], call=i, t=t, phase=phase, held=h, drop=drop, switch=sw,
                             ox=op[oi, 0] - eef[0], oy=op[oi, 1] - eef[1], oz=op[oi, 2] - eef[2], dist=dist,
                             kx=op[bi, 0] - eef[0], ky=op[bi, 1] - eef[1], kz=op[bi, 2] - eef[2],
                             cx=ab[:, 0].sum(), cy=ab[:, 1].sum(), cz=ab[:, 2].sum(), grip=ab[:, 6].mean(),
                             gx=ag[:, 0].sum(), gy=ag[:, 1].sum(), gz=ag[:, 2].sum(), ggrip=ag[:, 6].mean(),
                             ex=eef[0], ey=eef[1], ez=eef[2]))
            feats.append(d["feat_av"][i][-1].reshape(72, -1))  # step 9, (72 cells, 256) in CELL order
            share.append(d["share"][i][5:].mean(0).reshape(72))  # E_attn share, steps 5–9
            g = d["gt_step"][i][5:].mean(0).reshape(72)
            gt.append(g / max(g.sum(), 1e-12))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "frames.csv", index=False)
    np.savez(OUT / "data.npz", feat=np.stack(feats).astype(np.float16), share=np.stack(share), gt=np.stack(gt))
    print(f"{len(df)} calls, {df.ep.nunique()} eps; phase {df.phase.value_counts().to_dict()}; "
          f"drop+ {int(np.nansum(df['drop']))}/{int(df.held.sum())}; switch {int(df.switch.sum())}")


def content(args: argparse.Namespace) -> None:
    """Query-independent cell contents: the KV values themselves (phase40 v_pool: cam1/cam2 pooled 8×8 × 256;
    v_instr: first 16 instruction tokens × 256), flattened and reduced to 256 dims per cell by PCA over all calls
    (unsupervised). textrest values were not stored: those 18 cells are left out (avail = False)."""
    import torch

    df = pd.read_csv(OUT / "frames.csv")
    vp, vi = [], []
    for e in df.ep.unique():
        with np.load(P40 / "influence" / "eps" / f"{e}.npz") as z:
            a, b, t = z["v_pool"], z["v_instr"], z["t"]
        calls = df.loc[df.ep == e, "call"].to_numpy()
        assert len(calls) == len(t) and (calls == np.arange(len(t))).all()
        vp.append(a)
        vi.append(b)
    vp, vi = np.concatenate(vp), np.concatenate(vi)  # (n, 18, 2, 64, 256), (n, 18, 16, 256)
    n = len(df)
    feat = np.zeros((n, 72, 256), np.float16)
    avail = np.zeros(72, bool)
    evr = np.zeros(72, np.float32)
    for L in range(18):
        for r, X in (("cam1", vp[:, L, 0]), ("cam2", vp[:, L, 1]), ("instr", vi[:, L])):
            X = torch.from_numpy(X.reshape(n, -1).astype(np.float32))
            X = X - X.mean(0)
            U, S, _ = torch.svd_lowrank(X, q=256, niter=4)
            c = CELL.index(f"{r}_L{L}")
            feat[:, c] = (U * S).numpy().astype(np.float16)
            avail[c] = True
            evr[c] = float((S**2).sum() / (X**2).sum())
        print(L, flush=True)
    np.savez(OUT / "content.npz", feat=feat, avail=avail, evr=evr)
    print("explained variance (PCA-256):", {CELL[c]: round(float(evr[c]), 3) for c in np.flatnonzero(avail)})


# ------------------------------------------------------------------ probes


def splits(g: np.ndarray, k: int, seed: int = 0) -> list[np.ndarray]:
    u = np.unique(g)
    np.random.default_rng(seed).shuffle(u)
    return [np.isin(g, q) for q in np.array_split(u, k)]


LAMS = np.logspace(-2, 4, 9)


def ridge_cv(X: np.ndarray, Y: np.ndarray, g: np.ndarray, gin: np.ndarray) -> np.ndarray:
    """Out-of-fold predictions: 5 folds by g, λ per fold by 3 inner folds by gin (standardised X, centred Y)."""
    P = np.zeros_like(Y)
    for f in splits(g, 5):
        Xt, Yt = X[~f], Y[~f]
        mu, sd = Xt.mean(0), Xt.std(0) + 1e-6
        Z, Ze = (Xt - mu) / sd, (X[f] - mu) / sd
        ym = Yt.mean(0)
        Yc = Yt - ym
        err = np.zeros(len(LAMS))
        for fi in splits(gin[~f], 3, 1):
            A, B = Z[~fi], Z[fi]
            G, AY = A.T @ A, A.T @ Yc[~fi]
            w, U = np.linalg.eigh(G)
            UAY = U.T @ AY
            for li, lam in enumerate(LAMS):
                W = U @ (UAY / (w + lam * len(A))[:, None])
                err[li] += ((B @ W - Yc[fi]) ** 2).sum()
        lam = LAMS[int(np.argmin(err))]
        W = np.linalg.solve(Z.T @ Z + lam * len(Z) * np.eye(Z.shape[1]), Z.T @ Yc)
        P[f] = Ze @ W + ym
    return P


def r2(y: np.ndarray, p: np.ndarray) -> float:
    y, p = y.reshape(len(y), -1), p.reshape(len(p), -1)
    den = ((y - y.mean(0)) ** 2).sum()
    return float(1 - ((y - p) ** 2).sum() / den) if den > 1e-12 else np.nan


def auc(y: np.ndarray, s: np.ndarray) -> float:
    y = y.astype(bool)
    if y.all() or (~y).all():
        return np.nan
    from scipy.stats import rankdata

    rk = rankdata(s)
    return float((rk[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def demean(a: np.ndarray, ep: np.ndarray) -> np.ndarray:
    out = a.astype(np.float64).copy()
    for e in np.unique(ep):
        m = ep == e
        out[m] -= out[m].mean(0)
    return out


TARGETS = {"rel_obj": ["ox", "oy", "oz"], "dist_obj": ["dist"], "rel_basket": ["kx", "ky", "kz"],
           "chunk": ["cx", "cy", "cz"], "grip": ["grip"]}
CLASS_T = ("phase", "switch", "drop")
PHASES = ("approach", "near", "held", "after")


def eval_feature(X: np.ndarray, df: pd.DataFrame, lab_masks: dict) -> dict:
    out = {}
    g, ep = df.layout.to_numpy(), df.ep.to_numpy()
    for tn, cols in TARGETS.items():
        Y = df[cols].to_numpy(np.float64)
        P = ridge_cv(X, Y, g, g)
        out[f"{tn}"] = r2(Y, P)
        for ln, m in lab_masks.items():
            out[f"{tn}|{ln}"] = r2(Y[m], P[m])
        Yd, Xd = demean(Y, ep), demean(X, ep)
        Pd = ridge_cv(Xd, Yd, g, g)
        out[f"{tn}_within"] = r2(Yd, Pd)
    # phase (4 classes, one-hot ridge → argmax), balanced accuracy
    Yp = np.stack([(df.phase == ph).to_numpy(float) for ph in PHASES], 1)
    Pp = ridge_cv(X, Yp, g, g)
    pred = Pp.argmax(1)
    true = Yp.argmax(1)
    out["phase_bacc"] = float(np.mean([(pred[true == c] == c).mean() for c in range(4) if (true == c).any()]))
    for ln, m in lab_masks.items():
        out[f"phase_bacc|{ln}"] = float(np.mean([(pred[m & (true == c)] == c).mean() for c in range(4)
                                                 if (m & (true == c)).any()]))
    for tn in ("switch", "drop"):
        ok = df[tn].notna().to_numpy()
        y = df[tn].to_numpy()[ok]
        s = ridge_cv(X[ok], y[:, None].astype(float), g[ok], g[ok])[:, 0]
        out[f"{tn}_auc"] = auc(y, s)
    return out


def probe(args: argparse.Namespace) -> None:
    df = pd.read_csv(OUT / "frames.csv")
    z = np.load(OUT / "data.npz")
    gt_share, e_share = z["gt"].mean(0), z["share"].mean(0)
    if args.feats == "content":
        zc = np.load(OUT / "content.npz")
        F, avail = zc["feat"].astype(np.float32), zc["avail"]
    else:
        F, avail = z["feat"].astype(np.float32), np.ones(72, bool)  # (n, 72, 256)
    lab_masks = {lb: (df.label == lb).to_numpy() for lb in ("succ", "fail_target", "fail_none", "fail_other")}
    order_gt = [c for c in np.argsort(-gt_share) if avail[c]]
    order_e = [c for c in np.argsort(-e_share) if avail[c]]
    res = []
    cells = np.flatnonzero(avail) if not args.cells else [CELL.index(c) for c in args.cells.split(",")]
    for c in cells:
        r = dict(feat=CELL[c], kind="cell", gt_share=float(gt_share[c]), e_share=float(e_share[c]),
                 **eval_feature(F[:, c], df, lab_masks))
        res.append(r)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if "|" not in k}, flush=True)
    groups = {"top4_gt": order_gt[:4], "top4_th05": order_e[:4], "bottom4_gt": order_gt[-4:],
              "cam2_L12-15": [CELL.index(f"cam2_L{L}") for L in range(12, 16)],
              "cam1_L12-15": [CELL.index(f"cam1_L{L}") for L in range(12, 16)],
              "instr_L12-15": [CELL.index(f"instr_L{L}") for L in range(12, 16)],
              "textrest_L12-15": [CELL.index(f"textrest_L{L}") for L in range(12, 16)]}
    groups = {k: v for k, v in groups.items() if avail[list(v)].all()}
    rng = np.random.default_rng(0)
    rest = [c for c in range(72) if avail[c] and c not in set(order_gt[:4]) | set(order_e[:4])]
    for i in range(args.n_random):
        groups[f"random4_{i}"] = rng.choice(rest, 4, replace=False)
    if args.cells:
        groups = {}
    for gname, idx in groups.items():
        X = F[:, list(idx)].reshape(len(df), -1)
        r = dict(feat=gname, kind="group", cells=",".join(CELL[c] for c in idx),
                 gt_share=float(gt_share[list(idx)].sum()), e_share=float(e_share[list(idx)].sum()),
                 **eval_feature(X, df, lab_masks))
        res.append(r)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if "|" not in k}, flush=True)
    X = df[["ex", "ey", "ez"]].to_numpy()  # control: eef position only
    res.append(dict(feat="eef_xyz", kind="control", **eval_feature(X, df, lab_masks)))
    res = pd.DataFrame(res)
    res.to_csv(OUT / f"probe{args.tag}.csv", index=False)


# ------------------------------------------------------------------ guidance / closed-loop


def guidance(args: argparse.Namespace) -> None:
    df = pd.read_csv(OUT / "frames.csv")
    b, gch = df[["cx", "cy", "cz"]].to_numpy(), df[["gx", "gy", "gz"]].to_numpy()
    dlt = gch - b
    rel = df[["ox", "oy", "oz"]].to_numpy()
    relk = df[["kx", "ky", "kz"]].to_numpy()

    def cos(a: np.ndarray, c: np.ndarray) -> np.ndarray:
        return (a * c).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(c, axis=1) + 1e-9)

    df["cos_delta_obj"], df["cos_base_obj"], df["cos_guided_obj"] = cos(dlt, rel), cos(b, rel), cos(gch, rel)
    df["cos_delta_basket"], df["cos_base_basket"] = cos(dlt, relk), cos(b, relk)
    df["cos_delta_base"] = cos(dlt, b)
    df["len_ratio"] = np.linalg.norm(gch, axis=1) / (np.linalg.norm(b, axis=1) + 1e-9)
    df["dgrip"] = df.ggrip - df.grip
    df["dz"] = dlt[:, 2]
    cols = ["cos_base_obj", "cos_guided_obj", "cos_delta_obj", "cos_base_basket", "cos_delta_basket", "cos_delta_base",
            "len_ratio", "dgrip", "dz"]
    t1 = df.groupby("phase")[cols].median().round(3)
    t1["n"] = df.groupby("phase").size()
    t2 = df.groupby(["label", "phase"])[cols].median().round(3)
    # gripper: does guidance close earlier when near? dgrip vs distance bins (pre-grasp)
    pre = df[df.phase.isin(["approach", "near"])].copy()
    pre["dbin"] = pd.cut(pre.dist, [0, 0.03, 0.05, 0.08, 0.12, 0.2, 1.0])
    t3 = pre.groupby("dbin", observed=True)[["grip", "ggrip", "dgrip"]].mean().round(3)
    t3["n"] = pre.groupby("dbin", observed=True).size()
    txt = ["## open-loop guidance (th05_p2) vs execution variables — median by phase", t1.to_string(), "",
           "## by label × phase", t2.to_string(), "", "## gripper command vs distance to the object (pre-grasp; mean)",
           t3.to_string()]
    (OUT / "guidance_summary.txt").write_text("\n".join(txt))
    df.to_csv(OUT / "guidance_frames.csv.gz", index=False)
    print("\n".join(txt))


def episode_events(steps: dict, t_succ: int | None) -> dict:
    held = held_series(steps["grasped"])
    onsets = [s for s in range(len(held)) if held[s] and (s == 0 or not held[s - 1])]
    releases = [s for s in range(1, len(held)) if held[s - 1] and not held[s]]
    drops = [s for s in releases if t_succ is None or t_succ > s + 20]
    closes = [s for s in range(1, len(steps["action"])) if steps["action"][s, 6] > 0 >= steps["action"][s - 1, 6]]
    first_close_z = float(steps["eef_pos"][closes[0], 2]) if closes else np.nan
    z = steps["eef_pos"][:, 2]
    # carry: eef height while held (relative to the height at grasp onset) and the height when a drop happens
    lift = [z[s: s + 30].max() - z[s] for s in onsets]
    hz = z[: len(held)][held]
    drop_z = [z[s] - z[next(o for o in reversed(onsets) if o < s)] for s in drops]
    return dict(carry_lift30=float(np.mean(lift)) if lift else np.nan,
                carry_z=float(hz.mean()) if len(hz) else np.nan,
                drop_dz=float(np.mean(drop_z)) if drop_z else np.nan,
                drop_after=float(np.mean([s - next(o for o in reversed(onsets) if o < s) for s in drops]))
                if drops else np.nan, n_onsets=len(onsets), n_drops=len(drops), n_closes=len(closes), first_grasp=onsets[0] if onsets else np.nan,
                first_close=closes[0] if closes else np.nan, first_close_z=first_close_z,
                held_steps=int(held.sum()), n_steps=len(held))


def closed(args: argparse.Namespace) -> None:
    out = []
    for run in ("pos-base", "pos-th05_p2"):
        for line in (RUNS / run / "jobs/pro-obj-position/episodes.jsonl").read_text().splitlines():
            r = json.loads(line)
            tgt = r["pro_task"].split("pick_up_the_")[1].split("_and_place")[0] + "_1"
            g = r["first_grasp_object"]
            lab = "succ" if r["success"] else "fail_none" if g is None else "fail_target" if g == tgt else "fail_other"
            with np.load(RUNS / run / "jobs/pro-obj-position" / r["steps_file"]) as z:
                st = {k: z[k] for k in z.files}
            ev = episode_events(st, r.get("t_orig") if r["success"] else None)
            out.append(dict(run=run, task=r["task_id"], level=r["level"], init=r["init_idx"], label=lab, **ev))
    df = pd.DataFrame(out)
    df.to_csv(OUT / "closed_events.csv", index=False)
    b = df[df.run == "pos-base"].set_index(["task", "level", "init"])
    g = df[df.run == "pos-th05_p2"].set_index(["task", "level", "init"])
    j = b.join(g, lsuffix="_b", rsuffix="_g")
    cols = ["n_onsets", "n_drops", "n_closes", "first_grasp", "first_close", "first_close_z", "held_steps",
            "carry_lift30", "carry_z", "drop_dz", "drop_after"]
    t1 = df.groupby(["run", "label"])[cols].mean().round(2)
    t1["n"] = df.groupby(["run", "label"]).size()
    tr = j.groupby(["label_b", "label_g"])[[f"{c}_{s}" for c in ("n_drops", "n_onsets", "first_grasp", "carry_lift30", "drop_after")
                                             for s in ("b", "g")]].mean().round(2)
    tr["n"] = j.groupby(["label_b", "label_g"]).size()
    txt = ["## closed-loop events by run × outcome (means)", t1.to_string(), "",
           "## paired: base outcome → th05_p2 outcome (means of the same episodes)", tr.to_string()]
    (OUT / "closed_summary.txt").write_text("\n".join(txt))
    print("\n".join(txt))


def summary(args: argparse.Namespace) -> None:
    """Influence ↔ decodability across cells; fixed groups vs random groups; per frame type."""
    from scipy.stats import spearmanr

    res = pd.read_csv(OUT / f"probe{args.tag}.csv")
    cells = res[res.kind == "cell"].copy()
    mets = [c for c in res.columns if c not in ("feat", "kind", "cells", "gt_share", "e_share") and "|" not in c]
    txt = [f"## probe{args.tag}: {len(cells)} cells", "",
           "## Spearman across cells: influence share vs decodability (all cells / camera cells only / layers 8–17)"]
    cam = cells.feat.str.startswith("cam")
    deep = cells.feat.str.extract(r"_L(\d+)")[0].astype(int) >= 8
    rows = []
    for m in mets:
        r = dict(metric=m)
        for nm, sel in (("all", slice(None)), ("cam", cam), ("cam_L8-17", cam & deep)):
            c = cells[sel]
            r[f"rho_gt_{nm}"] = spearmanr(c.gt_share, c[m]).statistic
            r[f"rho_e_{nm}"] = spearmanr(c.e_share, c[m]).statistic
        top = cells.sort_values("gt_share", ascending=False)
        r["cam2_L14"] = float(cells.loc[cells.feat == "cam2_L14", m].iloc[0])
        r["rank_cam2_L14"] = int((cells[m] > r["cam2_L14"]).sum() + 1)
        r["median_cell"] = float(cells[m].median())
        r["best_cell"] = cells.loc[cells[m].idxmax(), "feat"]
        r["best"] = float(cells[m].max())
        r["top1_gt"] = top.feat.iloc[0]
        rows.append(r)
    t = pd.DataFrame(rows).set_index("metric")
    txt += [t.round(3).to_string(), ""]
    grp = res[res.kind.isin(["group", "control"])].set_index("feat")
    rnd = grp[grp.index.str.startswith("random4")]
    g2 = grp[~grp.index.str.startswith("random4")][mets].copy()
    g2.loc["random4 mean"] = rnd[mets].mean()
    g2.loc["random4 max"] = rnd[mets].max()
    txt += ["## groups (4 cells concatenated) vs 10 random 4-cell groups", g2.round(3).T.to_string(), ""]
    labs = ("succ", "fail_target", "fail_none", "fail_other")
    lm = [f"{t_}|{lb}" for t_ in ("rel_obj", "dist_obj", "rel_basket", "chunk", "grip", "phase_bacc") for lb in labs]
    sel = res[res.feat.isin(["cam2_L14", "instr_L16", "cam1_L14", "cam2_L8", "top4_gt", "top4_th05", "random4_0",
                             "eef_xyz"])].set_index("feat")
    sub = sel[[c for c in lm if c in sel.columns]].T
    txt += ["## per frame type (fail_none = never grasped: object = instructed target)", sub.round(3).to_string()]
    (OUT / f"summary{args.tag}.txt").write_text("\n".join(txt))
    print("\n".join(txt))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "content", "probe", "guidance", "closed", "summary"])
    ap.add_argument("--feats", choices=["content", "read"], default="content")
    ap.add_argument("--cells", default="")
    ap.add_argument("--n-random", type=int, default=10)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    {"build": build, "content": content, "probe": probe, "guidance": guidance, "closed": closed, "summary": summary}[args.cmd](args)


if __name__ == "__main__":
    main()
