"""T090: compare π0.5 LIBERO checkpoints key by key (all as openpi-PyTorch state dicts).

- official: gs://openpi-assets/checkpoints/pi05_libero (openpi JAX/Orbax, train config pi05_libero: 30k steps from
  pi05_base, action_horizon 10, discrete_state_input False), converted with vlabench_convert.py --source …
- lerobot/pi05_libero_base (= lerobot/pi05_libero, which now redirects there; fp32)
- lerobot/pi05_libero_finetuned (= …_v044; our "pi05lib": 6k more steps from lerobot/pi05_libero, bf16 + fp32)
- lerobot/pi05_base (scale reference: how far a LIBERO fine-tune moves from its base)

Keys are compared after dropping lerobot's "model." prefix and the expert's lm_head (not in the JAX params; unused).
Per key: bitwise equal, max |Δ|, relative ‖Δ‖/‖ref‖; for a bf16 checkpoint also whether it equals the reference rounded
to bf16. Output: per-key CSV and a per-module summary.

    python ckpt_compare.py --official <dir with model.safetensors> --out <dir>
"""

from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import pandas as pd
import torch
from safetensors import safe_open

HUB = "/cache/huggingface/hub"


def hub_file(repo: str) -> str:
    return glob.glob(f"{HUB}/models--lerobot--{repo}/snapshots/*/model.safetensors")[0]


def norm_key(k: str) -> str | None:
    k = k.removeprefix("model.")
    if k == "paligemma_with_expert.gemma_expert.lm_head.weight":
        return None
    return k


def module_of(k: str) -> str:
    if "vision_tower" in k:
        return "vision (SigLIP)"
    if "multi_modal_projector" in k:
        return "projector"
    if "lm_head" in k or "embed_tokens" in k:
        return "VLM embed / lm_head"
    if "paligemma" in k:
        return "VLM layers (Gemma 2B)"
    if "gemma_expert" in k:
        return "action expert (Gemma 300M)"
    return "action / time projections"


class Ckpt:
    def __init__(self, path: str):
        self.f = safe_open(path, framework="pt")
        self.keys = {nk: k for k in self.f.keys() if (nk := norm_key(k)) is not None}
        self.dtypes = {nk: str(self.f.get_slice(k).get_dtype()) for nk, k in self.keys.items()}

    def get(self, nk: str) -> torch.Tensor:
        return self.f.get_tensor(self.keys[nk])


def compare(x: Ckpt, ref: Ckpt, name: str) -> pd.DataFrame:
    rows = []
    for k in sorted(set(x.keys) | set(ref.keys)):
        if k not in x.keys or k not in ref.keys:
            rows.append(dict(pair=name, key=k, module=module_of(k), status="missing in " + ("x" if k not in x.keys else "ref")))
            continue
        a, b = x.get(k), ref.get(k)
        if a.shape != b.shape:
            rows.append(dict(pair=name, key=k, module=module_of(k), status=f"shape {tuple(a.shape)} vs {tuple(b.shape)}"))
            continue
        a32, b32 = a.float(), b.float()
        d = a32 - b32
        rows.append(dict(
            pair=name, key=k, module=module_of(k), status="ok", numel=a.numel(), dtype_x=x.dtypes[k], dtype_ref=ref.dtypes[k],
            equal=bool(torch.equal(a32, b32)),
            equal_bf16=bool(torch.equal(a32.bfloat16(), b32.bfloat16())),
            max_abs=float(d.abs().max()), rel=float(d.norm() / b32.norm().clamp_min(1e-30)),
            ref_norm=float(b32.norm())))
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df.status == "ok"]
    g = ok.groupby(["pair", "module"])
    out = pd.DataFrame(dict(
        n_keys=g.size(), numel=g.numel.sum(), frac_equal=g.equal.mean(), frac_equal_bf16=g.equal_bf16.mean(),
        max_abs=g.max_abs.max(), rel_median=g.rel.median(), rel_max=g.rel.max()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--official", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    off = Ckpt(str(Path(a.official) / "model.safetensors"))
    base = Ckpt(hub_file("pi05_libero_base"))
    ft = Ckpt(hub_file("pi05_libero_finetuned"))
    pb = Ckpt(hub_file("pi05_base"))
    pairs = [("lerobot_libero_base vs official", base, off), ("lerobot_finetuned vs official", ft, off),
             ("lerobot_finetuned vs lerobot_libero_base", ft, base), ("lerobot_libero_base vs lerobot_pi05_base", base, pb),
             ("official vs lerobot_pi05_base", off, pb)]
    dfs = []
    for name, x, r in pairs:
        df = compare(x, r, name)
        print(f"{name}: keys {len(df)}, not ok {int((df.status != 'ok').sum())}", flush=True)
        dfs.append(df)
    df = pd.concat(dfs)
    df.to_csv(out / "per_key.csv", index=False)
    s = summarize(df)
    s.to_csv(out / "summary.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(s.to_string(float_format=lambda v: f"{v:.3g}"))
        bad = df[df.status != "ok"]
        if len(bad):
            print(bad[["pair", "key", "status"]].to_string())
        # largest relative differences per pair
        ok = df[df.status == "ok"]
        for p, g in ok.groupby("pair"):
            print(f"\n{p}: top rel")
            print(g.nlargest(5, "rel")[["key", "rel", "max_abs", "equal"]].to_string(index=False))


if __name__ == "__main__":
    main()
