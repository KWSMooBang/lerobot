"""Circuit tracing T059 (a): what drives the graphs' dense features? Variance decomposition on the T054 sweep.

T054 found that the biggest graph nodes are *dense* features (on for 30–70% of a region's tokens in every frame)
whose effect comes from how much their value varies. This splits that variation, per feature, into parts with a
narrow meaning, all cross-fitted over two halves of the episodes (means estimated on one half, variance
explained measured on the other, then swapped):

VLM features (per region cam1 / cam2 / text, activation a[n, j] for frame n and position j):
  pos      the fixed per-position mean m[j] (a constant pattern over the image / text slots)
  task     + the per-task mean at each position m[task, j] (scene layout, prompt words)
  frame    + one offset per frame on top of that (the whole frame up or down: "situation"), of which
           sit_fit = the part predicted by episode progress and gripper width (cubic + interaction)
  content  the rest: which positions are larger in this frame beyond the task pattern (local content)
  tokid    (text only, separately) share explained by the token id alone
Action-expert features (a[n, k, c] at denoising step k, chunk position c):
  stepc    the per (step, chunk position) mean (noise level / position in the chunk)
  input    + a linear-quadratic function of that step's noisy action input x_k[c] (7 dims; reconstructed
           exactly as x_k = a_final + 0.1 Σ_{i≥k} v_i, the sampler being x_{k+1} = x_k − 0.1 v_k)
  vel      + (instead of input) the same function of the velocity v_k[c] the expert outputs at that step
  task / frame as above, after step, chunk position and input

Usage: python phase9_dense.py --sweep <phase4/run1> --out <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REG = {"cam1": slice(0, 256), "cam2": slice(256, 512), "text": slice(768, 968)}


def group_mean(vals: np.ndarray, keys: np.ndarray, w: np.ndarray, n_keys: int) -> tuple[np.ndarray, np.ndarray]:
    s = np.bincount(keys, weights=vals * w, minlength=n_keys)
    c = np.bincount(keys, weights=w, minlength=n_keys)
    return s / np.maximum(c, 1e-9), c


def sit_design(prog: np.ndarray, grip: np.ndarray) -> np.ndarray:
    p, g = prog, (grip - grip.mean()) / (grip.std() + 1e-9)
    return np.stack([np.ones_like(p), p, p**2, p**3, g, g**2, g**3, p * g], 1)


def vlm_decomp(a: np.ndarray, m: np.ndarray, task: np.ndarray, fold: np.ndarray, prog: np.ndarray,
               grip: np.ndarray, tok: np.ndarray | None) -> dict[str, float]:
    """a, m: (N, P) activation and validity; returns shares of the total (test-fold) sum of squares."""
    n_frames, n_pos = a.shape
    nt = int(task.max()) + 1
    j = np.broadcast_to(np.arange(n_pos), a.shape)
    tk = np.broadcast_to(task[:, None], a.shape)
    ss = dict(tot=0.0, pos=0.0, task=0.0, frame=0.0, sit=0.0, content=0.0, tokid=0.0)
    for f in (0, 1):
        tr = (fold != f)[:, None] & m
        te = (fold == f)[:, None] & m
        mu = a[tr].mean()
        mpos, _ = group_mean(a[tr], j[tr], np.ones(tr.sum()), n_pos)
        mtask, ctask = group_mean(a[tr], (tk * n_pos + j)[tr], np.ones(tr.sum()), nt * n_pos)
        mtask = np.where(ctask > 0, mtask, mpos[np.arange(nt * n_pos) % n_pos])
        r_pos = a - mpos[j]
        r_task = a - mtask[tk * n_pos + j]
        ss["tot"] += ((a - mu) ** 2)[te].sum()
        ss["pos"] += ((a - mu) ** 2)[te].sum() - (r_pos**2)[te].sum()
        ss["task"] += (r_pos**2)[te].sum() - (r_task**2)[te].sum()
        # per-frame offset of the task residual, and its fit by progress / gripper (fit on the training fold)
        cnt = m.sum(1)
        off = np.where(cnt > 0, (r_task * m).sum(1) / np.maximum(cnt, 1), 0.0)
        X = sit_design(prog, grip)
        trn, ten = (fold != f) & (cnt > 0), (fold == f) & (cnt > 0)
        beta = np.linalg.lstsq(X[trn] * np.sqrt(cnt[trn, None]), off[trn] * np.sqrt(cnt[trn]), rcond=None)[0]
        ss["frame"] += (cnt * off**2)[ten].sum()
        ss["sit"] += (cnt * (off**2 - (off - X @ beta) ** 2))[ten].sum()
        ss["content"] += (((r_task - off[:, None]) ** 2) * m)[fold == f].sum()
        if tok is not None:
            uniq, inv = np.unique(tok, return_inverse=True)
            inv = inv.reshape(tok.shape)
            mt, ct = group_mean(a[tr], inv[tr], np.ones(tr.sum()), len(uniq))
            pred = np.where(ct[inv] > 0, mt[inv], mu)
            ss["tokid"] += ((a - mu) ** 2)[te].sum() - ((a - pred) ** 2)[te].sum()
    tot = ss.pop("tot")
    out = {k: v / tot for k, v in ss.items()}
    if tok is None:
        out.pop("tokid")
    return out


def quad(z: np.ndarray) -> np.ndarray:
    return np.concatenate([np.ones(z.shape[:-1] + (1,)), z, z**2], -1)


def ae_decomp(a: np.ndarray, xin: np.ndarray, vel: np.ndarray, task: np.ndarray, fold: np.ndarray) -> dict[str, float]:
    """a: (N, K, C); xin, vel: (N, K, C, 7)."""
    n, nk, nc = a.shape
    kc = np.broadcast_to((np.arange(nk)[:, None] * nc + np.arange(nc)[None])[None], a.shape)
    ss = dict(tot=0.0, stepc=0.0, input=0.0, vel=0.0, task=0.0, frame=0.0)
    nt = int(task.max()) + 1
    for f in (0, 1):
        tr, te = fold != f, fold == f
        mu = a[tr].mean()
        mkc, _ = group_mean(a[tr].ravel(), kc[tr].ravel(), np.ones(a[tr].size), nk * nc)
        r = a - mkc[kc]
        ss["tot"] += ((a[te] - mu) ** 2).sum()
        ss["stepc"] += ((a[te] - mu) ** 2).sum() - (r[te] ** 2).sum()
        res = {}
        for name, z in (("input", xin), ("vel", vel)):
            rr = np.empty_like(r)
            for k in range(nk):  # a separate linear-quadratic map per step (FiLM / noise level differ by step)
                Z = quad(z[:, k])  # (N, C, 15)
                beta = np.linalg.lstsq(Z[tr].reshape(-1, Z.shape[-1]), r[tr, k].ravel(), rcond=None)[0]
                rr[:, k] = r[:, k] - Z @ beta
            ss[name] += (r[te] ** 2).sum() - (rr[te] ** 2).sum()
            res[name] = rr
        rin = res["input"]
        mt, _ = group_mean(rin[tr].mean((1, 2)), task[tr], np.ones(tr.sum()), nt)
        r2 = rin - mt[task][:, None, None]
        ss["task"] += (rin[te] ** 2).sum() - (r2[te] ** 2).sum()
        off = r2.mean((1, 2))
        ss["frame"] += (off[te] ** 2).sum() * nk * nc
    tot = ss.pop("tot")
    return {k: v / tot for k, v in ss.items()}


def text_segments(sw: Path, out: Path) -> None:
    """Text features: where the variance sits — instruction words, State numbers, or the ';\nAction:' tail —
    and where the within-task (frame-to-frame) variance sits."""
    z = np.load(sw / "sweep.npz")
    fr = pd.read_csv(sw / "frames.csv")
    cards = [c for c in json.loads((sw / "cards.json").read_text()) if c["stream"] == "pre"]
    vocab = {int(k): v for k, v in json.loads((sw / "vocab.json").read_text()).items()}
    tok, m = z["tok"], z["tokm"].astype(bool)
    seg = np.full(tok.shape, 2)  # 0 instruction, 1 State numbers, 2 tail
    for n in range(len(tok)):
        words = [vocab.get(int(t), "?") for t in tok[n]]
        i_state = words.index(" State")
        i_end = words.index(";", i_state)
        seg[n, :i_state] = 0
        seg[n, i_state + 2 : i_end] = 1
        seg[n, i_state : i_state + 2] = 2
    task = pd.factorize(fr.task)[0]
    rows = []
    for i, c in enumerate(cards):
        if c["main_region"] != "text" or c["kind"] != "dense":
            continue
        a = z["vlm"][:, i, 768:968].astype(np.float64)
        mu = a[m].mean()
        # within-task variance at the same slot (tokens of the instruction are fixed per task; State digits vary)
        key = task[:, None] * 200 + np.arange(200)[None]
        mt, _ = group_mean(a[m], key[m], np.ones(m.sum()), int(task.max() + 1) * 200)
        r = a - mt[key]
        tot, wt = ((a - mu) ** 2)[m].sum(), (r**2)[m].sum()
        row = dict(name=c["name"], sum_ate=c["sum_ate"], within_task_share=wt / tot)
        for sname, sv in (("instr", 0), ("state", 1), ("tail", 2)):
            mm = m & (seg == sv)
            row[f"tok_frac_{sname}"] = mm.sum() / m.sum()
            row[f"ss_{sname}"] = ((a - mu) ** 2)[mm].sum() / tot
            row[f"within_{sname}"] = (r**2)[mm].sum() / max(wt, 1e-12)
            row[f"mean_{sname}"] = a[mm].mean()
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("sum_ate", ascending=False)
    df.to_csv(out / "text_segments.csv", index=False)
    print(df.round(3).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase4/run1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--segments", action="store_true", help="only the text-segment breakdown")
    args = ap.parse_args()
    sw, out = Path(args.sweep), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.segments:
        text_segments(sw, out)
        return
    z = np.load(sw / "sweep.npz")
    fr = pd.read_csv(sw / "frames.csv")
    cards = json.loads((sw / "cards.json").read_text())
    task = pd.factorize(fr.task)[0]
    rng = np.random.default_rng(0)
    perm = rng.permutation(fr.episode_index.nunique()) % 2  # random episode halves (balanced across suites)
    fold = perm[pd.factorize(fr.episode_index)[0]]
    prog = fr.progress.to_numpy(float)
    st = z["state"]
    grip = (st[:, 6] - st[:, 7]).astype(float)
    pad, tok, tokm = z["pad"], z["tok"], z["tokm"]
    vlm = z["vlm"]
    rows = []
    iv = 0
    for c in cards:
        if c["stream"] != "pre":
            continue
        a_all = vlm[:, iv].astype(np.float64)
        iv += 1
        for r, sl in REG.items():
            dens = c["density"][r]
            if dens < 0.02:
                continue
            a = a_all[:, sl]
            m = tokm.astype(bool) if r == "text" else pad[:, sl].astype(bool)
            d = vlm_decomp(a, m, task, fold, prog, grip, tok if r == "text" else None)
            rows.append(dict(name=c["name"], stream="vlm", region=r, main=(r == c["main_region"]), kind=c["kind"],
                             density=dens, sum_ate=c["sum_ate"], confidence=c["confidence"], label=c["label"],
                             cv=float(a[m].std() / max(a[m].mean(), 1e-9)), **d))
    act, vel = z["act"].astype(np.float64), z["vel"].astype(np.float64)
    nk = vel.shape[1]
    xin = np.stack([act + 0.1 * vel[:, k:].sum(1) for k in range(nk)], 1)  # (N, K, C, 7) noisy input at step k
    ae = z["ae"]
    ia = 0
    for c in cards:
        if c["stream"] != "suf":
            continue
        a = ae[:, ia].astype(np.float64)
        ia += 1
        d = ae_decomp(a, xin, vel, task, fold)
        rows.append(dict(name=c["name"], stream="ae", region="action", main=True, kind=c["kind"],
                         density=c["density"], sum_ate=c["sum_ate"], confidence=c["confidence"], label=c["label"],
                         cv=float(a.std() / max(a.mean(), 1e-9)), **d))
    df = pd.DataFrame(rows)
    df.to_csv(out / "dense_decomp.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    cols_v = ["name", "region", "kind", "density", "sum_ate", "cv", "pos", "task", "frame", "sit", "content", "tokid"]
    v = df[(df.stream == "vlm") & df.main].sort_values("sum_ate", ascending=False)
    print(v[cols_v].round(3).to_string(index=False))
    cols_a = ["name", "kind", "density", "sum_ate", "cv", "stepc", "input", "vel", "task", "frame"]
    print(df[df.stream == "ae"].sort_values("sum_ate", ascending=False)[cols_a].round(3).to_string(index=False))
    # Σ|TE|-weighted shares by stream × kind
    summ = []
    for (s, k), g in pd.concat([v, df[df.stream == "ae"]]).groupby(["stream", "kind"]):
        w = g.sum_ate / g.sum_ate.sum()
        keys = ["pos", "task", "frame", "sit", "content"] if s == "vlm" else ["stepc", "input", "vel", "task", "frame"]
        summ.append(dict(stream=s, kind=k, n=len(g), **{kk: float((g[kk] * w).sum()) for kk in keys}))
    sm = pd.DataFrame(summ)
    sm.to_csv(out / "dense_decomp_summary.csv", index=False)
    print(sm.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
