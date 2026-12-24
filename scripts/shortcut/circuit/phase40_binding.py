"""Circuit tracing T102 (stage 40) (b'): does a KV cell hold "where the object the instruction names is" (instruction ↔
object binding), also in shortcut-failure frames? (official pi05_libero, LIBERO-PRO Object position, pre-grasp calls).

Why: the target's xy is a function of the (task, level) layout, so any image feature decodes it (cam1 L2 R² 0.96) and a
success → failure probe only tests layout transfer (failures sit in other layouts). Here every pre-grasp frame is run
with its own instruction and with the training instruction of every other LIBERO-Object target present in the scene
(same image, same state): the label is the position of the object the instruction names, so a probe can only fit it by
reading the instruction-object binding.

extract (GPU): per (frame, instruction): cache values 2×2-pooled per camera at the chosen layers, mean instruction-token
  value per layer, and the open-loop action chunk (10 Euler steps, fixed noise per frame) → its xy displacement.
probe (CPU): PCA (fit on train) + ridge, grouped 5-fold CV by layout (task × level; stricter) and by episode:
  R² of the named object's xy, binding accuracy (decoded xy nearest the named object among the scene's objects);
  in fail_other frames with the true instruction: decoded nearer the true target or the grasped (wrong) object.
  Behaviour: the action under instruction j heads to object j (nearest by angle)?

Usage: python phase40_binding.py extract --gpu 5 [--limit-eps 2]   (sc-layout venv)
       python phase40_binding.py probe
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE.parent), str(HERE.parent / "sae")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import numpy as np  # noqa: E402

ROOT = Path("/outputs/VLA-MI/circuit_tracing/phase40_influence")
LAYERS = (0, 2, 4, 6, 8, 10, 11, 12, 13, 14, 15, 16, 17)
N_IMG = 256


def seed_of(*parts: object) -> int:
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:8], "little") & (2**63 - 1)


def episodes(frames_dir: Path) -> tuple[list[dict], dict[str, str]]:
    eps = [json.loads(x) for x in (frames_dir / "episodes.jsonl").read_text().splitlines()]
    instr_of = {}  # target object → its training instruction
    for r in eps:
        instr_of.setdefault(r["target"], r["instruction"])
    return eps, instr_of


def label_of(r: dict) -> str:
    g = r["first_grasp_object"]
    return "succ" if r["success"] else "fail_none" if g is None else "fail_target" if g == r["target"] else "fail_other"


def extract(args: argparse.Namespace) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch

    from collect import gpu_lock
    from common import load_policy
    from phase11_listen import listen_tools

    fdir = ROOT / "frames_pos_object"
    out = ROOT / "binding" / "eps"
    out.mkdir(parents=True, exist_ok=True)
    eps, instr_of = episodes(fdir)
    if args.limit_eps:
        eps = eps[: args.limit_eps]
    with ExitStack() as stack:
        if not args.no_lock:
            gpu_lock(stack, [args.gpu], allow_any=True)
        policy, pre, post, _ep, env_post, *_ = load_policy("pi05", args.checkpoint, "libero_object", 10, "cuda")
        model = policy.model
        prefix, sample, _ = listen_tools(policy)
        H, D = model.config.chunk_size, model.config.max_action_dim
        from lerobot.utils.constants import ACTION

        def unnorm(a: torch.Tensor) -> np.ndarray:
            steps = [env_post({ACTION: post(a[:, k])})[ACTION] for k in range(a.shape[1])]
            return torch.stack([s.float().cpu() for s in steps], 1).numpy()

        t_all = time.time()
        for ei, r in enumerate(eps):
            tag = f"task{r['task_id']:02d}_{r['level']}_init{r['init_idx']:02d}"
            if (out / f"{tag}.npz").exists():
                continue
            fr = np.load(fdir / r["frames"])
            names = fr["obj_names"].tolist()
            objs = [n for n in names if n in instr_of]  # targets of some LIBERO-Object task present in this scene
            assert r["target"] in objs, (tag, objs)
            objs = [r["target"]] + [o for o in objs if o != r["target"]]
            sents = [instr_of[o] for o in objs]
            g_t = r["first_grasp_t"] or 10**9
            calls = [i for i, t in enumerate(fr["t"].tolist()) if t < g_t]
            vp, vi, disp, acts = [], [], [], []
            for c in calls:
                n = len(sents)
                tt = lambda x: torch.from_numpy(x).permute(2, 0, 1).float().div(255)[None].repeat(n, 1, 1, 1)  # noqa
                ob = pre({"observation.images.image": tt(fr["image"][c]), "observation.images.image2": tt(fr["image2"][c]),
                          "observation.state": torch.from_numpy(fr["state"][c]).float()[None].repeat(n, 1),
                          "task": list(sents)})
                with torch.inference_mode():
                    pad, layers, tokens, masks = prefix(ob)
                    P, lt = pad.shape[1], tokens.shape[1]
                    off = P - lt
                    noise = torch.randn(1, H, D, generator=torch.Generator().manual_seed(seed_of(tag, c))).cuda()
                    a = sample(pad, layers, noise.expand(n, -1, -1).contiguous())  # (n, H, 7) normalised
                    full = torch.zeros(n, H, D, device="cuda")
                    full[..., :7] = a
                    ua = unnorm(full)  # (n, H, 7)
                    pools, ins = [], []
                    m = masks.bool()  # (n, lt)
                    for L in LAYERS:
                        v = layers[L][1][:, 0].float()  # (n, P, d)
                        img = v[:, : 2 * N_IMG].reshape(n, 2, 8, 2, 8, 2, -1).mean((3, 5)).reshape(n, 2, 64, -1)
                        pools.append(img.half().cpu())
                        tv = v[:, off:]
                        ins.append(((tv * m[..., None]).sum(1) / m.sum(1, keepdim=True)).half().cpu())
                vp.append(torch.stack(pools, 1).numpy())  # (n, nL, 2, 64, d)
                vi.append(torch.stack(ins, 1).numpy())  # (n, nL, d)
                disp.append(ua[:, :, :3].sum(1))  # (n, 3)
                acts.append(ua)
            np.savez(out / f"{tag}.npz", meta=json.dumps(dict(r, label=label_of(r), objs=objs)),
                     calls=np.asarray(calls), t=fr["t"][calls], v_pool=np.asarray(vp), v_ins=np.asarray(vi),
                     disp=np.asarray(disp), acts=np.asarray(acts), obj_pos=fr["obj_pos"][calls],
                     eef=fr["eef_pos"][calls], obj_names=np.asarray(names))
            print(f"[{time.strftime('%H:%M:%S')}] [{ei + 1}/{len(eps)}] {tag} {len(calls)} calls × {len(sents)} instr "
                  f"total {(time.time() - t_all) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------ probe


def groups_split(g: np.ndarray, k: int, seed: int = 0) -> list[np.ndarray]:
    u = np.unique(g)
    np.random.default_rng(seed).shuffle(u)
    return [np.isin(g, p) for p in np.array_split(u, k)]


def pca_ridge(Xtr: np.ndarray, Ytr: np.ndarray, Xte: np.ndarray, gtr: np.ndarray, ncomp: int = 256) -> np.ndarray:
    import torch

    X = torch.from_numpy(Xtr).float()
    mu = X.mean(0)
    X = X - mu
    q = min(ncomp, X.shape[0] - 1, X.shape[1])
    U, S, V = torch.svd_lowrank(X, q=q, niter=3)
    Z = (X @ V).double()
    Ze = ((torch.from_numpy(Xte).float() - mu) @ V).double()
    sd = Z.std(0).clamp(min=1e-6)
    Z, Ze = Z / sd, Ze / sd
    Y = torch.from_numpy(Ytr).double()
    ym = Y.mean(0)
    Y = Y - ym
    lams = np.logspace(-1, 4, 11)
    err = np.zeros(len(lams))
    for f in groups_split(gtr, 3, 1):
        fi = torch.from_numpy(f)
        A, B = Z[~fi], Z[fi]
        G = A.T @ A
        AtY = A.T @ Y[~fi]
        for li, lam in enumerate(lams):
            W = torch.linalg.solve(G + lam * torch.eye(G.shape[0], dtype=G.dtype), AtY)
            err[li] += float(((B @ W - Y[fi]) ** 2).sum())
    lam = lams[int(np.argmin(err))]
    W = torch.linalg.solve(Z.T @ Z + lam * torch.eye(Z.shape[1], dtype=Z.dtype), Z.T @ Y)
    return (Ze @ W + ym).numpy()


def probe(args: argparse.Namespace) -> None:
    import pandas as pd
    import torch

    torch.set_num_threads(args.threads)
    bdir = ROOT / "binding"
    rows = []
    F_vp, F_vi = [], []
    for p in sorted((bdir / "eps").glob("*.npz")):
        with np.load(p) as z:
            d = {k: z[k] for k in z.files}  # NpzFile re-reads an array on every d[key]
        if len(d["calls"]) == 0:
            continue
        m = json.loads(str(d["meta"]))
        names = d["obj_names"].tolist()
        objs = m["objs"]
        grasp = m["first_grasp_object"]
        keep = np.zeros((len(d["calls"]), len(objs)), bool)
        for ci in range(len(d["calls"])):
            op = d["obj_pos"][ci][:, :2]
            eef = d["eef"][ci][:2]
            # candidates = named objects on the table (PRO scenes park unused objects ~10 m away)
            on = [j for j, o in enumerate(objs) if np.abs(op[names.index(o)]).max() < 0.5]
            if 0 not in on:
                continue
            cand = [names.index(objs[j]) for j in on]
            for j in on:
                keep[ci, j] = True
                o = objs[j]
                oi = names.index(o)
                # behaviour: angle of the chunk xy displacement vs eef → each candidate object
                dv = d["disp"][ci, j, :2]
                ang = [np.dot(dv, op[k] - eef) / (np.linalg.norm(dv) * np.linalg.norm(op[k] - eef) + 1e-9) for k in cand]
                rows.append(dict(ep=p.stem, layout=f"{m['task_id']}_{m['level']}", label=m["label"], call=ci,
                                 grasp=grasp or "", n_cand=len(on),
                                 t=int(d["t"][ci]), instr_j=on.index(j), obj=o, true=j == 0, x=op[oi, 0], y=op[oi, 1],
                                 tx=op[cand[0], 0], ty=op[cand[0], 1],
                                 gx=op[names.index(grasp), 0] if grasp else np.nan,
                                 gy=op[names.index(grasp), 1] if grasp else np.nan,
                                 act_heads=objs[on[int(np.argmax(ang))]], act_cos_named=ang[on.index(j)],
                                 cand=json.dumps([op[k].tolist() for k in cand])))
        kf = keep.reshape(-1)
        F_vp.append(d["v_pool"].reshape(-1, *d["v_pool"].shape[2:])[kf])  # (kept calls × instr, nL, 2, 64, d)
        F_vi.append(d["v_ins"].reshape(-1, *d["v_ins"].shape[2:])[kf])
    df = pd.DataFrame(rows)
    VP = np.concatenate(F_vp)  # (samples, nL, 2, 64, d)
    VI = np.concatenate(F_vi)  # (samples, nL, d)
    print(f"{len(df)} samples, {df.ep.nunique()} eps, {df.layout.nunique()} layouts; "
          f"{df[df.true].label.value_counts().to_dict()}", flush=True)
    # behaviour: does the action head to the named object?
    df["act_ok"] = df.act_heads == df.obj
    beh = df.groupby(["label", "true"]).act_ok.mean().unstack().round(3)
    fo = df[(df.label == "fail_other") & df.true]
    Y = df[["x", "y"]].to_numpy()
    cands = [np.asarray(json.loads(c)) for c in df.cand]
    res = []
    layers = [int(x) for x in args.layers.split(",")] if args.layers else list(LAYERS)
    for L in layers:
        li = LAYERS.index(L)
        for fname, X in ((f"cam1_L{L}", VP[:, li, 0].reshape(len(df), -1)), (f"cam2_L{L}", VP[:, li, 1].reshape(len(df), -1)),
                         (f"instr_L{L}", VI[:, li])):
            X = X.astype(np.float32)
            for gname in ("layout", "ep"):
                g = df[gname].to_numpy()
                P = np.zeros_like(Y)
                for f in groups_split(g, 5):
                    P[f] = pca_ridge(X[~f], Y[~f], X[f], g[~f])
                err = np.linalg.norm(P - Y, axis=1)
                bind = np.array([int(np.argmin(np.linalg.norm(c - p, axis=1))) == j
                                 for c, p, j in zip(cands, P, df.instr_j)])
                r = dict(feat=fname, group=gname,
                         r2=float(1 - ((Y - P) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()))
                for lb in ("succ", "fail_other", "fail_target", "fail_none"):
                    mm = (df.label == lb).to_numpy()
                    r[f"bind_{lb}"] = float(bind[mm].mean()) if mm.any() else np.nan
                    r[f"err_{lb}"] = float(err[mm].mean()) if mm.any() else np.nan
                mm = ((df.label == "fail_other") & df.true).to_numpy()
                dt = np.linalg.norm(P[mm] - df[["tx", "ty"]].to_numpy()[mm], axis=1)
                dg = np.linalg.norm(P[mm] - df[["gx", "gy"]].to_numpy()[mm], axis=1)
                r["fo_true_nearer_target"] = float((dt < dg).mean())
                r["fo_true_bind"] = float(bind[mm].mean())
                ms = ((df.label == "succ") & df.true).to_numpy()
                r["succ_true_bind"] = float(bind[ms].mean())
                res.append(r)
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    res = pd.DataFrame(res)
    res.to_csv(bdir / "binding_probe.csv", index=False)
    df.drop(columns=["cand"]).to_csv(bdir / "binding_samples.csv.gz", index=False)
    txt = ["## behaviour: open-loop action chunk heads (by angle) to the named object (rows: label, cols: true instr)",
           beh.to_string(),
           "chance (1 / n candidates) by label: " + str((1 / df[df.true].n_cand).groupby(df[df.true].label).mean()
                                                        .round(3).to_dict()),
           f"fail_other, true instruction: action heads to the true target {fo.act_ok.mean():.3f}, "
           f"to the object later grasped {(fo.act_heads == fo.grasp).mean():.3f}",
           "", "## binding probe (PCA-256 + ridge, grouped 5-fold CV)", res.round(3).to_string()]
    (bdir / "binding_summary.txt").write_text("\n".join(txt))
    print("\n".join(txt))


def diffmap(args: argparse.Namespace) -> None:
    """Same frame, different instruction: where in the image does the cell's value change? Per (frame, instruction j)
    D_j = V_j − mean over the frame's instructions (2×2-pooled tokens); map = ‖D_j‖ per token (8×8). Low-capacity
    readout (centroid u, v, their squares / product, argmax token; + eef xy for the wrist camera) → named object xy,
    grouped CV by layout; binding = decoded xy nearest the named object. Also the instruction share of each cell:
    mean ‖D_j‖ / ‖V_j‖ over tokens."""
    import pandas as pd

    bdir = ROOT / "binding"
    grid = np.stack(np.meshgrid(np.arange(8), np.arange(8)), -1).reshape(64, 2).astype(float)  # (u = col, v = row)
    recs = []  # one per (frame, instr j, layer, cam)
    for p in sorted((bdir / "eps").glob("*.npz")):
        with np.load(p) as z:
            d = {k: z[k] for k in z.files}
        if len(d["calls"]) == 0:
            continue
        m = json.loads(str(d["meta"]))
        names = d["obj_names"].tolist()
        objs = m["objs"]
        for ci in range(len(d["calls"])):
            op = d["obj_pos"][ci][:, :2]
            on = [j for j, o in enumerate(objs) if np.abs(op[names.index(o)]).max() < 0.5]
            if 0 not in on or len(on) < 2:
                continue
            V = d["v_pool"][ci][on].astype(np.float32)  # (n_on, nL, 2, 64, dd)
            D = V - V.mean(0, keepdims=True)
            mp = np.linalg.norm(D, axis=-1)  # (n_on, nL, 2, 64)
            share = (mp / np.linalg.norm(V, axis=-1).clip(1e-6)).mean(-1)  # (n_on, nL, 2)
            w = mp / mp.sum(-1, keepdims=True).clip(1e-9)
            cen = w @ grid  # (n_on, nL, 2, 2)
            am = grid[mp.argmax(-1)]  # (n_on, nL, 2, 2)
            cand = json.dumps([op[names.index(objs[j])].tolist() for j in on])
            for jj, j in enumerate(on):
                o = op[names.index(objs[j])]
                for li, L in enumerate(LAYERS):
                    for c in range(2):
                        recs.append((p.stem, f"{m['task_id']}_{m['level']}", m["label"], ci, jj, j == 0, L, c, o[0], o[1],
                                     *cen[jj, li, c], *am[jj, li, c], share[jj, li, c], *d["eef"][ci][:2], cand))
    df = pd.DataFrame(recs, columns=["ep", "layout", "label", "call", "jj", "true", "layer", "cam", "x", "y", "cu", "cv",
                                     "au", "av", "share", "ex", "ey", "cand"])
    print(f"{len(df)} records", flush=True)
    res = []
    for (L, c), g in df.groupby(["layer", "cam"]):
        g = g.reset_index(drop=True)
        F = np.stack([g.cu, g.cv, g.cu ** 2, g.cv ** 2, g.cu * g.cv, g.au, g.av] +
                     ([g.ex, g.ey, g.cu * g.ex, g.cv * g.ey] if c == 1 else []), 1)
        Y = g[["x", "y"]].to_numpy()
        P = np.zeros_like(Y)
        for f in groups_split(g.layout.to_numpy(), 5):
            A = np.c_[F[~f], np.ones((~f).sum())]
            W = np.linalg.lstsq(A, Y[~f], rcond=None)[0]
            P[f] = np.c_[F[f], np.ones(f.sum())] @ W
        bind = np.array([int(np.argmin(np.linalg.norm(np.asarray(json.loads(cs)) - pp, axis=1))) == j
                         for cs, pp, j in zip(g.cand, P, g.jj)])
        r = dict(layer=L, cam=("cam1", "cam2")[c], instr_share=float(g.share.mean()),
                 r2=float(1 - ((Y - P) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()), bind_all=float(bind.mean()),
                 chance=float((1 / g.groupby(["ep", "call"]).jj.transform("count")).mean()))
        for lb in ("succ", "fail_other", "fail_target", "fail_none"):
            mm = (g.label == lb).to_numpy()
            r[f"bind_{lb}"] = float(bind[mm].mean())
            r[f"bind_{lb}_true"] = float(bind[mm & g.true.to_numpy()].mean())
        res.append(r)
    res = pd.DataFrame(res)
    res.to_csv(bdir / "diffmap.csv", index=False)
    txt = res.round(3).to_string()
    (bdir / "diffmap_summary.txt").write_text(txt)
    print(txt)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "probe", "diffmap"])
    ap.add_argument("--gpu", type=int, default=5)
    ap.add_argument("--checkpoint", default="openpi:pi05_libero")
    ap.add_argument("--limit-eps", type=int, default=0)
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--layers", default="")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    {"extract": extract, "probe": probe, "diffmap": diffmap}[args.cmd](args)


if __name__ == "__main__":
    main()
