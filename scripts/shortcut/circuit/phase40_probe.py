"""Circuit tracing T102 (stage 40) (b): is the correct scene state readable from the KV cells in shortcut-failure
frames, and where does the th05_p2 guidance push the action? (LIBERO-PRO Object position, pre-grasp policy calls).

Data: phase40_replay.py frames (object positions at every call, clean-scene reference) + phase40_influence.py eps
(cache values 2×2-pooled per camera, action-attention-weighted cell values, base / guided action chunks).
Targets per frame: target object xy (world), target − eef xy, lure xy (object nearest the target's position in the
clean LIBERO-Object scene; frames whose nearest object is farther than 5 cm have no lure).
Probes: kernel (dual) ridge on the standardised cell features, λ by grouped inner CV. Cells: cam1 / cam2 pooled values
per layer; attention-weighted value per (layer × region) at step 9; controls: proprio state only, shuffled labels.
Evaluations:
  cv      grouped (episode) 5-fold CV over every pre-grasp frame → R² per frame label
  s2f     train on succ frames, test on fail_other / fail_target: R², and the share of fail_other frames whose
          decoded target is nearer the true target than the lure
  t0      first call only (eef at home, no approach motion to read), grouped CV
Guidance: per frame, chunk displacement Σ a[:3] of base and guided actions vs the eef→target and eef→lure directions.

Usage: python phase40_probe.py --root <phase40_influence> [--cells cam2:12,cam2:14,...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REGIONS = ("cam1", "cam2", "instr", "textrest")
LURE_MAX = 0.05


def load(root: Path) -> tuple[pd.DataFrame, dict]:
    ref = json.loads((root / "frames_pos_object" / "clean_ref.json").read_text())
    rows, feats = [], {"v_pool": [], "feat_av": [], "state": []}
    for p in sorted((root / "influence" / "eps").glob("pro_*.npz")):
        with np.load(p) as z:  # NpzFile re-reads an array on every d[key]: load once
            d = {k: z[k] for k in ("meta", "t", "a_base", "a_guided", "v_pool", "feat_av")}
        m = json.loads(str(d["meta"]))
        with np.load(m["wire"]) as z:
            fr = {k: z[k] for k in ("obj_names", "obj_pos", "t", "eef_pos", "state")}
        names = fr["obj_names"].tolist()
        r = ref[str(m["task"])]
        tgt = m["target"]
        ti = names.index(tgt)
        train_xy = np.asarray(r["obj_pos"])[0, r["names"].index(tgt), :2]
        p0 = fr["obj_pos"][0, :, :2]
        dist = np.linalg.norm(p0 - train_xy, axis=1)
        cand = [i for i, n in enumerate(names) if n != tgt and not n.startswith("basket")]
        li = min(cand, key=lambda i: dist[i])
        has_lure = bool(dist[li] < LURE_MAX)
        tmap = {int(t): i for i, t in enumerate(fr["t"].tolist())}
        g_t = m.get("grasp_t") or 10**9
        for i, t in enumerate(d["t"].tolist()):
            if t >= g_t:
                continue
            j = tmap[int(t)]
            op = fr["obj_pos"][j]
            eef = fr["eef_pos"][j]
            disp_b = d["a_base"][i][:, :3].sum(0)
            disp_g = d["a_guided"][i][:, :3].sum(0)
            rows.append(dict(ep=p.stem, task=m["task"], level=m["level"], init=m["init"], label=m["label"],
                             grasp_obj=m["grasp_obj"] or "", target=tgt, lure=names[li] if has_lure else "",
                             lure_dist=float(dist[li]), t=t, call=i, tx=op[ti, 0], ty=op[ti, 1],
                             lx=op[li, 0] if has_lure else np.nan, ly=op[li, 1] if has_lure else np.nan,
                             ex=eef[0], ey=eef[1], ez=eef[2],
                             wx=op[names.index(m["grasp_obj"]), 0] if m["grasp_obj"] and m["grasp_obj"] != tgt else np.nan,
                             wy=op[names.index(m["grasp_obj"]), 1] if m["grasp_obj"] and m["grasp_obj"] != tgt else np.nan,
                             bx=disp_b[0], by=disp_b[1], bz=disp_b[2], gx=disp_g[0], gy=disp_g[1], gz=disp_g[2]))
            feats["v_pool"].append(d["v_pool"][i])
            feats["feat_av"].append(d["feat_av"][i][-1])  # step 9
            feats["state"].append(fr["state"][j])
    df = pd.DataFrame(rows)
    return df, {k: np.stack(v) for k, v in feats.items()}


def kfold_groups(groups: np.ndarray, k: int, seed: int = 0) -> list[np.ndarray]:
    u = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(u)
    parts = np.array_split(u, k)
    return [np.isin(groups, p) for p in parts]


LAMS = np.logspace(-2, 5, 15)


def ridge_dual(Xtr: torch.Tensor, Ytr: torch.Tensor, Xte: torch.Tensor, lam: float) -> torch.Tensor:
    K = Xtr @ Xtr.T
    a = torch.linalg.solve(K + lam * torch.eye(K.shape[0], dtype=K.dtype), Ytr)
    return Xte @ (Xtr.T @ a)


def fit_predict(X: np.ndarray, Y: np.ndarray, groups: np.ndarray, tr: np.ndarray, te: np.ndarray) -> np.ndarray:
    """Standardise on train, pick λ by grouped 3-fold inner CV (eigendecomposition per fold), predict test."""
    Xt = torch.from_numpy(X[tr]).double()
    mu, sd = Xt.mean(0), Xt.std(0).clamp(min=1e-6)
    Xt = (Xt - mu) / sd
    Xe = (torch.from_numpy(X[te]).double() - mu) / sd
    Yt = torch.from_numpy(Y[tr]).double()
    ym = Yt.mean(0)
    Yt = Yt - ym
    s = Xt.shape[1] ** 0.5
    Xt, Xe = Xt / s, Xe / s
    err = np.zeros(len(LAMS))
    for f in kfold_groups(groups[tr], 3, 1):
        fi = torch.from_numpy(f)
        A, B = Xt[~fi], Xt[fi]
        K = A @ A.T
        w, U = torch.linalg.eigh(K)
        UtY = U.T @ Yt[~fi]
        KB = B @ A.T
        for li, lam in enumerate(LAMS):
            a = U @ (UtY / (w + lam)[:, None])
            err[li] += float(((KB @ a - Yt[fi]) ** 2).sum())
    lam = LAMS[int(np.argmin(err))]
    return (ridge_dual(Xt, Yt, Xe, lam) + ym).numpy()


def r2(y: np.ndarray, p: np.ndarray) -> float:
    den = ((y - y.mean(0)) ** 2).sum()
    if den < 1e-4 * len(y) * 1e-2:  # (near) constant target in this subset (e.g. fail_none: target never moves)
        return float("nan")
    return float(1 - ((y - p) ** 2).sum() / den)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/outputs/VLA-MI/circuit_tracing/phase40_influence")
    ap.add_argument("--layers", default="0,2,4,6,8,10,12,13,14,15,16,17")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--feats", default="", help="comma list of feature names to probe (default: all)")
    ap.add_argument("--targets", default="target_xy,target_rel,eef_xy")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    root = Path(args.root)
    df, F = load(root)
    out = root / "probe"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "frames.csv", index=False)
    print(f"{len(df)} pre-grasp frames, {df.ep.nunique()} eps; labels {df.label.value_counts().to_dict()}; "
          f"lure for {df.lure.ne('').mean():.2f} of frames", flush=True)
    groups = df.ep.to_numpy()
    feats: dict[str, np.ndarray] = {}
    for L in map(int, args.layers.split(",")):
        for ci, cam in enumerate(("cam1", "cam2")):
            feats[f"{cam}_L{L}"] = F["v_pool"][:, L, ci].reshape(len(df), -1).astype(np.float32)
        for ri, rg in enumerate(REGIONS):
            feats[f"av_{rg}_L{L}"] = F["feat_av"][:, L, ri].astype(np.float32)
    feats["state"] = F["state"].astype(np.float32)
    rng = np.random.default_rng(0)
    targets = {"target_xy": df[["tx", "ty"]].to_numpy(), "target_rel": (df[["tx", "ty"]].to_numpy() -
                                                                        df[["ex", "ey"]].to_numpy()),
               "eef_xy": df[["ex", "ey"]].to_numpy()}
    res = []
    lab = df.label.to_numpy()
    succ, fo = lab == "succ", lab == "fail_other"
    hasl = df.lure.ne("").to_numpy()
    t0 = (df.call == 0).to_numpy()
    keep_f = set(args.feats.split(",")) if args.feats else set(feats)
    keep_t = set(args.targets.split(","))
    for fname, X in feats.items():
        if fname not in keep_f:
            continue
        for tname, Y in targets.items():
            if tname not in keep_t:
                continue
            # grouped 5-fold CV over all frames
            P = np.zeros_like(Y)
            for f in kfold_groups(groups, 5):
                P[f] = fit_predict(X, Y, groups, ~f, f)
            r = dict(feat=fname, target=tname, cv_all=r2(Y, P))
            for lb in ("succ", "fail_other", "fail_target", "fail_none"):
                m = lab == lb
                r[f"cv_{lb}"] = r2(Y[m], P[m]) if m.sum() > 5 else np.nan
                r[f"cv_err_{lb}"] = float(np.linalg.norm(Y[m] - P[m], axis=1).mean()) if m.sum() else np.nan
            # shuffled-label control (permute episodes' labels)
            perm = rng.permutation(len(Y))
            Ps = np.zeros_like(Y)
            for f in kfold_groups(groups, 5):
                Ps[f] = fit_predict(X, Y[perm], groups, ~f, f)
            r["cv_shuffled"] = r2(Y[perm], Ps)
            # succ → fail
            te = ~succ
            Pt = fit_predict(X, Y, groups, succ, te)
            Yt = Y[te]
            for lb in ("fail_other", "fail_target"):
                m = lab[te] == lb
                r[f"s2f_{lb}"] = r2(Yt[m], Pt[m]) if m.sum() > 5 else np.nan
                r[f"s2f_err_{lb}"] = float(np.linalg.norm(Yt[m] - Pt[m], axis=1).mean()) if m.sum() else np.nan
            if tname == "target_xy":  # decoded target nearer the true target or the lure (fail_other with a lure)
                m = (lab[te] == "fail_other") & hasl[te]
                lure = df[["lx", "ly"]].to_numpy()[te][m]
                dt = np.linalg.norm(Pt[m] - Yt[m], axis=1)
                dl = np.linalg.norm(Pt[m] - lure, axis=1)
                r["s2f_fo_nearer_target"] = float((dt < dl).mean()) if m.sum() else np.nan
                r["s2f_fo_n_lure"] = int(m.sum())
            # first call only
            if t0.sum() > 20:
                P0 = np.zeros((t0.sum(), Y.shape[1]))
                g0 = groups[t0]
                for f in kfold_groups(g0, 5):
                    P0[f] = fit_predict(X[t0], Y[t0], g0, ~f, f)
                r["t0_cv"] = r2(Y[t0], P0)
            res.append(r)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    res = pd.DataFrame(res)
    res.to_csv(out / "probe_results.csv", index=False)
    # guidance direction vs eef→target / eef→lure: lure = object at the target's clean position (≤ 5 cm), and for
    # fail_other episodes also the object the episode grasped instead ("wrong")

    def cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)

    summ = []
    for lname, cx, cy, mask in (("lure", "lx", "ly", hasl), ("wrong", "wx", "wy", df.wx.notna().to_numpy())):
        g = df[mask].copy()
        to_t = g[["tx", "ty"]].to_numpy() - g[["ex", "ey"]].to_numpy()
        to_l = g[[cx, cy]].to_numpy() - g[["ex", "ey"]].to_numpy()
        db, dg = g[["bx", "by"]].to_numpy(), g[["gx", "gy"]].to_numpy()
        g["cos_base_target"], g[f"cos_base_{lname}"] = cos(db, to_t), cos(db, to_l)
        g["cos_guided_target"], g[f"cos_guided_{lname}"] = cos(dg, to_t), cos(dg, to_l)
        g[f"cos_delta_t-{lname}"] = cos(dg - db, to_t - to_l)
        g["delta_norm"] = np.linalg.norm(dg - db, axis=1)
        g.to_csv(out / f"guidance_dirs_{lname}.csv", index=False)
        cs = ["cos_base_target", f"cos_base_{lname}", "cos_guided_target", f"cos_guided_{lname}", f"cos_delta_t-{lname}",
              "delta_norm"]
        t = g.groupby("label")[cs].median().round(3)
        t["n"] = g.groupby("label").size()
        summ.append(f"### vs {lname}\n" + t.to_string())
    txt = ["## probes (R²; err in m) — target xy is a function of the (task, level) layout: read with that caveat",
           res.round(3).to_string(), "", "## guidance direction (median cos of chunk xy displacement)", *summ]
    (out / "probe_summary.txt").write_text("\n".join(txt))
    print("\n".join(txt))


if __name__ == "__main__":
    main()
