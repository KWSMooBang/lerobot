"""T061 parity summary: lerobot bf16 / fp32 vs openpi JAX on the same 50 frames × noises (CPU).

    python scripts/shortcut/droid/parity_summary.py <t061 dir>

Reads <dir>/bf16/parity_inputs.npz (inputs, noise, bf16 preds), <dir>/fp32_p50/preds.npz, <dir>/jax_preds.npz.
Distances in openpi-normalized action space (joints 0–6), each relative to the noise spread of the reference
(same frame, other noise seed). Also: prompt token equality (lerobot tokenizer vs openpi tokens).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import droid_common as dc  # noqa: E402

J = slice(0, 7)


def d2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """per (frame, seed) mean squared difference over chunk × joints, normalized space."""
    return ((dc.openpi_normalize(a.astype(np.float64), "actions")[..., J]
             - dc.openpi_normalize(b.astype(np.float64), "actions")[..., J]) ** 2).mean(axis=(-1, -2))


def spread(p: np.ndarray) -> np.ndarray:
    S = p.shape[1]
    return np.mean([d2(p[:, a], p[:, b]) for a in range(S) for b in range(a + 1, S)], axis=0)


def main() -> None:
    root = Path(sys.argv[1])
    inp = np.load(root / "bf16" / "parity_inputs.npz")
    bf = inp["preds"]
    n = bf.shape[0]
    fp = np.load(root / "fp32_p50" / "preds.npz")["preds"][:n]
    jx = np.load(root / "jax_preds.npz")
    jp = jx["preds"]
    out: dict = {"frames": int(n), "seeds": int(bf.shape[1])}
    sp_j, sp_f = spread(jp), spread(fp)
    out["spread_jax"] = float(sp_j.mean())
    out["spread_fp32"] = float(sp_f.mean())
    for name, a, b in (("bf16_vs_jax", bf, jp), ("fp32_vs_jax", fp, jp), ("bf16_vs_fp32", bf, fp)):
        d = d2(a, b)
        grip = ((a[..., 7] > 0.5) == (b[..., 7] > 0.5)).mean()
        out[name] = {
            "d_mean": float(d.mean()),
            "d_median": float(np.median(d)),
            "d_over_jax_spread_median": float(np.median(d.mean(1) / sp_j)),
            "max_abs_unnorm": float(np.abs(a - b).max()),
            "grip_agree": float(grip),
        }
    # prompt tokens: lerobot tokenizer on the same prompt + openpi-normalized state bins
    from common import load_tokenizer

    tok = load_tokenizer()
    same = 0
    diffs = []
    for i in range(n):
        st = dc.openpi_normalize(inp["state"][i].astype(np.float32), "state")
        bins = np.digitize(st, bins=np.linspace(-1, 1, 257)[:-1]) - 1
        text = str(inp["prompt"][i]).strip().replace("_", " ").replace("\n", " ")
        ours = tok.encode(f"Task: {text}, State: {' '.join(map(str, bins))};\nAction: ")
        theirs = [int(t) for t in jx["tokens"][i] if t >= 0]
        if ours == theirs:
            same += 1
        else:
            diffs.append(i)
    out["prompt_tokens_identical"] = f"{same}/{n}"
    out["prompt_token_diff_frames"] = diffs
    (root / "parity_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
