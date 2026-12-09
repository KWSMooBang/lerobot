"""Circuit tracing T059 (a2): which of the 32 noisy-action input dims do the action expert's layer-0 features read?

π0.5 pads the 7 LIBERO action dims to 32; the sampler starts from N(0, 1) noise in all 32, and the padded dims
stay pure noise (x_t = t·ε there). T059 (a) found that the 7 real dims of the noisy input explain on average 36%
of the dense layer-0 features' variance. This computes, from the weights, the direct-path gradient of each
feature's pre-activation with respect to the input x_t:

    g_f(t) = W_inᵀ [ (1 + scale(t)) ⊙ W_enc[f] ⊙ (1 + γ(t)) / σ ]          (∈ R^32)

(action_in_proj W_in; adaRMS scale of the layer-0 post-attention norm at time t; transcoder FiLM γ(t) and input
scale σ; the common 1/rms factor, the RMSNorm projection and the attention path are left out). With unit-variance
noise the share ‖g_f[:7]‖² / ‖g_f‖² is the share of the feature's input variance that comes from the real dims at
t = 1. Validation: cosine between g_f[:7] and the linear coefficients regressed on the T054 sweep at step 0.

Usage: python phase9_ae_input.py --out <dir> [--sweep <phase4/run1>] [--ckpt <model.safetensors>]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F  # noqa: N812

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from transcoder import Transcoder, time_embedding  # noqa: E402

from lerobot.policies.common.vla_utils import create_sinusoidal_pos_embedding  # noqa: E402

DIMS = ["x", "y", "z", "rx", "ry", "rz", "grip"]
PFX = "model.paligemma_with_expert.gemma_expert.model.layers.0."


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sweep", default="/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase4/run1")
    ap.add_argument("--tc", default="/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase1/full/ae00")
    ap.add_argument("--ckpt", default="")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.ckpt:
        from huggingface_hub import hf_hub_download

        args.ckpt = hf_hub_download("lerobot/pi05_libero_finetuned", "model.safetensors")
    from safetensors import safe_open

    with safe_open(args.ckpt, "pt") as f:
        W = {k: f.get_tensor(k).float() for k in ("model.action_in_proj.weight", "model.time_mlp_in.weight",
                                                    "model.time_mlp_in.bias", "model.time_mlp_out.weight",
                                                    "model.time_mlp_out.bias", PFX + "post_attention_layernorm.dense.weight",
                                                    PFX + "post_attention_layernorm.dense.bias")}
    w_in = W["model.action_in_proj.weight"]  # (1024, 32)
    tc = Transcoder.load(Path(args.tc)).float()
    cards = [c for c in json.loads((Path(args.sweep) / "cards.json").read_text()) if c["stream"] == "suf"]
    sel = [c for c in cards if c["layer"] == 0]
    fids = torch.tensor([c["feature"] for c in sel])
    rows = []
    for k in (0, 5, 9):
        t = torch.tensor([1.0 - k / 10])
        te = create_sinusoidal_pos_embedding(t, 1024, min_period=4e-3, max_period=4.0, device=torch.device("cpu")).float()
        cond = F.silu(F.linear(F.silu(F.linear(te, W["model.time_mlp_in.weight"], W["model.time_mlp_in.bias"])),
                               W["model.time_mlp_out.weight"], W["model.time_mlp_out.bias"]))
        mod = F.linear(cond, W[PFX + "post_attention_layernorm.dense.weight"], W[PFX + "post_attention_layernorm.dense.bias"])
        scale = mod.chunk(3, -1)[0][0]
        with torch.no_grad():
            gb = tc.film(time_embedding(t, tc.cfg.t_dim))
            gam = gb.chunk(2, -1)[0][0]
            d = (1 + scale)[None] * tc.W_enc[fids] * (1 + gam)[None] / tc.x_sd[None]  # (nF, 1024) in u-space
            g = d @ w_in  # (nF, 32)
        # input variance per dim at time t: real dims t²·1 + (1−t)²·Var(a_norm) ≈ t² + (1−t)²; pad dims t²
        tv = float(t)
        var_real, var_pad = tv**2 + (1 - tv) ** 2, tv**2
        for i, c in enumerate(sel):
            gi = g[i].numpy()
            e_real, e_pad = (gi[:7] ** 2).sum() * var_real, (gi[7:] ** 2).sum() * var_pad
            top = int(np.abs(gi[:7]).argmax())
            rows.append(dict(name=c["name"], step=k, sum_ate=c["sum_ate"], share_real=e_real / (e_real + e_pad),
                             top_real_dim=DIMS[top], top_real_sign=float(np.sign(gi[top])),
                             top_real_share_of_real=float(gi[top] ** 2 / (gi[:7] ** 2).sum()),
                             g=gi.round(5).tolist()))
    df = pd.DataFrame(rows)
    # validation against the sweep: linear coefficients of activation on x_0[:7] at step 0
    z = np.load(Path(args.sweep) / "sweep.npz")
    act, vel = z["act"].astype(np.float64), z["vel"].astype(np.float64)
    x0 = act + 0.1 * vel.sum(1)  # (N, C, 7)
    ae = z["ae"]
    order = [c["name"] for c in cards]
    cos = {}
    for c in sel:
        a = ae[:, order.index(c["name"]), 0].astype(np.float64).ravel()
        X = np.concatenate([np.ones((a.size, 1)), x0.reshape(-1, 7)], 1)
        beta = np.linalg.lstsq(X, a, rcond=None)[0][1:]
        gi = np.array(df[(df.name == c["name"]) & (df.step == 0)].g.iloc[0][:7])
        cos[c["name"]] = float(beta @ gi / (np.linalg.norm(beta) * np.linalg.norm(gi) + 1e-12))
    df["cos_sweep_step0"] = df.name.map(cos)
    df.drop(columns="g").to_csv(out / "ae0_input_dims.csv", index=False)
    np.save(out / "ae0_input_grad.npy", np.stack(df.g.to_numpy()))
    piv = df.pivot_table(index="name", columns="step", values="share_real")
    info = df[df.step == 0].set_index("name")[["sum_ate", "top_real_dim", "top_real_sign", "top_real_share_of_real",
                                               "cos_sweep_step0"]]
    res = info.join(piv.add_prefix("share_real_k")).sort_values("sum_ate", ascending=False)
    pd.set_option("display.width", 220)
    print(res.round(3).to_string())
    w = res.sum_ate / res.sum_ate.sum()
    print("Σ|TE|-weighted share of input variance from the 7 real dims:",
          {k: round(float((res[f"share_real_k{k}"] * w).sum()), 3) for k in (0, 5, 9)},
          "| median cos with sweep:", round(float(res.cos_sweep_step0.median()), 3))


if __name__ == "__main__":
    main()
