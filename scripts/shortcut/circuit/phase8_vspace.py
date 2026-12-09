"""Value-space structure of the goal signal (phase 8, T058): from the per-layer second moments of
Δv = v(swapped sentence) − v(own sentence) recorded by patch_hooks ("record"), write the principal directions
(bases for "proj" patches) and how concentrated the difference is.

    python scripts/shortcut/circuit/phase8_vspace.py <run dir> [--file dv_cam2_12-14.npz]

For each record_t*/<file>: per layer, eigenvectors of E[Δv Δvᵀ] (uncentred) → basis_<job>.npz with U<L>
(d × d, columns by decreasing eigenvalue); the share of E‖Δv‖² in the top k directions; the share of the mean
shift (‖E Δv‖² / E‖Δv‖²); and, across jobs, the overlap of the top-k subspaces (mean squared cosine of principal
angles). Since Δv flips sign with the swap direction, the subspaces (not signs) are compared.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KS = (1, 2, 4, 8, 16, 32, 64)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root")
    ap.add_argument("--file", default="dv_cam2_12-14.npz")
    a = ap.parse_args()
    root = Path(a.root)
    rows, bases = [], {}
    for f in sorted(root.glob(f"record_t*/{a.file}")):
        job = f.parent.name
        z = np.load(f)
        layers = sorted(int(k.split("_")[1]) for k in z.files if k.startswith("m2_"))
        U = {}
        for L in layers:
            n = int(z[f"n_{L}"])
            m2 = z[f"m2_{L}"] / n
            mu = z[f"sum_{L}"] / n
            w, v = np.linalg.eigh(m2)
            w, v = w[::-1].clip(min=0), v[:, ::-1]
            U[L] = v.astype(np.float32)
            tot = w.sum()
            r = dict(job=job, layer=L, n_pos=n, rms_dv=float(np.sqrt(tot)), mean_shift_share=float(mu @ mu / tot))
            r.update({f"top{k}": float(w[:k].sum() / tot) for k in KS})
            rows.append(r)
        bases[job] = U
        np.savez(root / f"basis_{job}_{Path(a.file).stem}.npz", **{f"U{L}": u for L, u in U.items()})
    tab = pd.DataFrame(rows)
    jobs = sorted(bases)
    over = []
    for i, j1 in enumerate(jobs):
        for j2 in jobs[i + 1:]:
            for L in sorted(set(bases[j1]) & set(bases[j2])):
                r = dict(a=j1, b=j2, layer=L)
                for k in KS:
                    s = np.linalg.svd(bases[j1][L][:, :k].T @ bases[j2][L][:, :k], compute_uv=False)
                    r[f"overlap{k}"] = float((s ** 2).mean())
                over.append(r)
    out = Path(a.root) / f"vspace_{Path(a.file).stem}.csv"
    tab.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    print(tab.round(3).to_string(index=False))
    if over:
        ov = pd.DataFrame(over)
        ov.to_csv(Path(a.root) / f"vspace_overlap_{Path(a.file).stem}.csv", index=False)
        print("\nsubspace overlap between jobs (mean cos² of principal angles; random k-dim in 256: k/256)")
        print(ov.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
