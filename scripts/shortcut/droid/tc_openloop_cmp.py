"""T064 (B): open-loop actions with MLPs replaced by transcoders vs the original policy (same frames, same noise).

    python scripts/shortcut/droid/tc_openloop_cmp.py <t064 dir>   (reads openloop_{none,vlm,ae,all}/preds.npz)

Metrics in openpi's normalized action space, joints 0–6 (as openloop.py):
- d_orig: mean (pred_scope − pred_orig)² per frame/seed, same noise; compared with the original's own noise
  spread (two seeds of the same frame) → ratio d_orig / spread (median over frames);
- err vs GT, and the zero-velocity / hold baselines;
- gripper decision agreement with the original (chunk) and with GT.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import droid_common as dc  # noqa: E402


def main() -> None:
    root = Path(sys.argv[1])
    base = np.load(root / "openloop_none" / "preds.npz")
    pn0 = dc.openpi_normalize(base["preds"].astype(np.float64), "actions")
    spread = base["spread"]
    js = slice(0, 7)
    out = {}
    for sc in ("none", "vlm", "ae", "all"):
        p = root / f"openloop_{sc}"
        if not (p / "preds.npz").exists():
            continue
        z = np.load(p / "preds.npz")
        assert (z["episode"] == base["episode"]).all() and (z["t"] == base["t"]).all()
        pn = dc.openpi_normalize(z["preds"].astype(np.float64), "actions")
        d = ((pn[..., js] - pn0[..., js]) ** 2).mean(axis=(-1, -2))  # (F, S)
        ratio = d.mean(1) / np.maximum(spread, 1e-12)
        g, g0 = z["preds"][..., 7] > dc.GRIPPER_THRESHOLD, base["preds"][..., 7] > dc.GRIPPER_THRESHOLD
        gt = z["gts"][:, None, :, 7] > dc.GRIPPER_THRESHOLD
        s = json.loads((p / "summary.json").read_text())
        out[sc] = {
            "d_orig_mean": float(d.mean()),
            "d_orig_median": float(np.median(d)),
            "ratio_to_spread_median": float(np.median(ratio)),
            "frac_ratio_gt3": float((ratio > 3).mean()),
            "err_mean": float(z["err"].mean()),
            "err_median": float(np.median(z["err"])),
            "spread_mean": float(np.nanmean(z["spread"])),
            "grip_agree_orig": float((g == g0).mean()),
            "grip_agree_gt": float((g == gt).mean()),
            "cos_chunk_mean": s["cos_chunk_mean"],
            "err_zero_mean": s["err_zero_mean"],
            "err_hold_mean": s["err_hold_mean"],
            "tc_replace": s["meta"].get("tc_replace"),
        }
    (root / "openloop_cmp.json").write_text(json.dumps(out, indent=1))
    for sc, r in out.items():
        print(sc, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "tc_replace"})


if __name__ == "__main__":
    main()
