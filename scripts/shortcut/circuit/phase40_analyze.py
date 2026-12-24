"""Circuit tracing T102 (stage 40) (a): how well each cheap estimator tracks the cells' true knockout effect.

Reads phase40_influence.py's eps/*.npz. Per frame × denoising step, over the 72 cells (18 layers × cam1 · cam2 · instr ·
textrest): Spearman(estimator, gt_step), top-1 match, top-5 recall; trajectory level (estimator mean over steps 5–9 vs
gt_s59, over all steps vs gt_all); th05 selection quality (share of the summed single-cell effect the selected cells
hold, vs the same number of true top cells; precision), also for an AtP-share threshold. Groups: frame type (clean ·
PRO succ · fail_target · fail_other · fail_none), step, pre/post first grasp.

Usage: python phase40_analyze.py --inf <phase40/influence>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

EST = ("mass", "vnorm", "eattn", "read", "oproj", "atp", "gxa")
REGIONS = ("cam1", "cam2", "instr", "textrest")
THRESH = 0.05


def topk(x: np.ndarray, k: int) -> set:
    return set(np.argsort(-x)[:k].tolist())


def load(inf: Path) -> tuple[pd.DataFrame, dict]:
    rows, arr = [], {k: [] for k in ("est", "gt_step", "gt_s59", "gt_all", "th_sel", "share")}
    for p in sorted((inf / "eps").glob("*.npz")):
        d = np.load(p)
        m = json.loads(str(d["meta"]))
        gt_t = m.get("grasp_t") or 10**9
        for i, t in enumerate(d["t"].tolist()):
            rows.append(dict(ep=p.stem, src=m["src"], label=m["label"] if m["src"] == "pro" else f"clean_{m['label']}",
                             task=m["task"], level=m["level"], init=m["init"], t=t,
                             phase="pre" if t < gt_t else "post"))
        for k in arr:
            arr[k].append(d[k])
    return pd.DataFrame(rows), {k: np.concatenate(v) for k, v in arr.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inf", default="/outputs/VLA-MI/circuit_tracing/phase40_influence/influence")
    args = ap.parse_args()
    inf = Path(args.inf)
    fr, A = load(inf)
    nf, N = A["est"].shape[:2]
    print(f"{nf} frames, {fr.ep.nunique()} episodes; labels {fr.label.value_counts().to_dict()}")
    est = A["est"].reshape(nf, N, 72, len(EST))
    gt = A["gt_step"].reshape(nf, N, 72)
    rows = []
    for f in range(nf):
        for k in range(N):
            g = gt[f, k]
            tg1, tg5 = int(np.argmax(g)), topk(g, 5)
            sel = A["th_sel"][f, k].reshape(-1)
            ns = int(sel.sum())
            cov = g[sel].sum() / g.sum() if ns else 0.0
            orc = np.sort(g)[::-1][:ns].sum() / g.sum() if ns else 0.0
            prec = len(set(np.flatnonzero(sel).tolist()) & topk(g, ns)) / ns if ns else np.nan
            atp = est[f, k, :, EST.index("atp")]
            sel_a = atp / atp.sum() >= THRESH
            r = dict(f=f, step=k, n_sel=ns, cov_th05=cov, cov_oracle=orc, prec_th05=prec,
                     n_sel_atp=int(sel_a.sum()), cov_atp05=g[sel_a].sum() / g.sum(),
                     top1_cell=f"{REGIONS[tg1 % 4]}_L{tg1 // 4}", top1_share=g.max() / g.sum())
            for j, nm in enumerate(EST):
                e = est[f, k, :, j]
                r[f"rho_{nm}"] = spearmanr(e, g)[0]
                r[f"top1_{nm}"] = float(int(np.argmax(e)) == tg1)
                r[f"top5_{nm}"] = len(topk(e, 5) & tg5) / 5
            rows.append(r)
    st = pd.DataFrame(rows).merge(fr.reset_index().rename(columns={"index": "f"}), on="f")
    st.to_csv(inf / "a_frame_step.csv.gz", index=False)
    cols = [f"{m}_{nm}" for m in ("rho", "top1", "top5") for nm in EST]
    out = []
    out.append("## (a) estimator vs per-step single-cell knockout (72 cells), median rho / mean top-1 / mean top-5 recall\n")
    tab = st.groupby("label")[cols].agg(lambda x: np.nanmedian(x) if x.name.startswith("rho") else np.nanmean(x))
    tab.loc["ALL"] = [np.nanmedian(st[c]) if c.startswith("rho") else np.nanmean(st[c]) for c in cols]
    out.append(tab.round(3).to_string())
    out.append("\n### by step (all frames)\n")
    out.append(st.groupby("step")[[f"rho_{nm}" for nm in EST]].median().round(3).to_string())
    out.append("\n### by phase\n")
    out.append(st.groupby(["phase"])[[f"rho_{nm}" for nm in EST] + [f"top1_{nm}" for nm in ("eattn", "atp")]]
               .agg({**{f"rho_{nm}": "median" for nm in EST}, "top1_eattn": "mean", "top1_atp": "mean"})
               .round(3).to_string())
    # trajectory level
    tr = []
    for f in range(nf):
        for name, ks in (("gt_s59", range(5, N)), ("gt_all", range(N))):
            g = A[name][f, :, :, 0].reshape(-1)
            r = dict(f=f, gt=name)
            for j, nm in enumerate(EST):
                e = est[f, list(ks), :, j].mean(0)
                r[f"rho_{nm}"] = spearmanr(e, g)[0]
                r[f"top1_{nm}"] = float(int(np.argmax(e)) == int(np.argmax(g)))
            # per-step GT summed over the steps (does the step-local effect predict the trajectory effect?)
            e = gt[f, list(ks)].sum(0)
            r["rho_gtstep"] = spearmanr(e, g)[0]
            r["top1_gtstep"] = float(int(np.argmax(e)) == int(np.argmax(g)))
            tr.append(r)
    tr = pd.DataFrame(tr).merge(fr.reset_index().rename(columns={"index": "f"}), on="f")
    tr.to_csv(inf / "a_traj.csv.gz", index=False)
    out.append("\n## trajectory-level GT (final chunk change), estimator averaged over the same steps\n")
    tcols = [f"rho_{nm}" for nm in (*EST, "gtstep")] + [f"top1_{nm}" for nm in ("eattn", "atp", "gtstep")]
    agg = {c: ("median" if c.startswith("rho") else "mean") for c in tcols}
    out.append(tr.groupby("gt").agg(agg).round(3).to_string())
    out.append(tr.groupby(["gt", "label"]).agg(agg).round(3).to_string())
    # th05 selection
    out.append("\n## th05 selection (E_attn share ≥ 0.05) vs true per-step effect\n")
    sc = ["n_sel", "cov_th05", "cov_oracle", "prec_th05", "n_sel_atp", "cov_atp05", "top1_share"]
    out.append(st.groupby("label")[sc].mean().round(3).to_string())
    out.append(st.groupby("step")[sc].mean().round(3).to_string())
    out.append("\n### most frequent true top-1 cell\n")
    out.append(st.groupby("label").top1_cell.agg(lambda x: x.value_counts(normalize=True).head(4).round(3).to_dict()).to_string())
    # mean share maps
    gsh = gt / gt.sum(-1, keepdims=True)
    esh = est[..., EST.index("eattn")] / est[..., EST.index("eattn")].sum(-1, keepdims=True)
    ash = est[..., EST.index("atp")] / est[..., EST.index("atp")].sum(-1, keepdims=True)
    maps = []
    for lab, idx in fr.groupby("label").groups.items():
        idx = np.asarray(list(idx))
        for k in range(N):
            for c in range(72):
                maps.append(dict(label=lab, step=k, layer=c // 4, region=REGIONS[c % 4],
                                 gt=gsh[idx, k, c].mean(), eattn=esh[idx, k, c].mean(), atp=ash[idx, k, c].mean()))
    pd.DataFrame(maps).to_csv(inf / "a_share_maps.csv.gz", index=False)
    txt = "\n".join(out)
    (inf / "a_summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
