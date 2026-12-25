"""Parity of our π0 port (openpi_pi0_libero.py) with openpi's own JAX policy (config pi0_libero) on the same LIBERO
observations and flow-matching noise. Inputs: an openpi_parity.py parity_inputs.npz (224 uint8 images, 8-d state,
prompts); the 50x32 noises are drawn here (seed 0).

  torch   (lerobot venv, GPU): Pi0Pre + wrapped predict_action_chunk (unnormalize + AbsoluteActions) -> torch_<dtype>.npz
  jax     (openpi env, GPU):   create_trained_policy(get_config("pi0_libero")) + infer(noise=…) -> jax_preds.npz
  compare: per-dim |torch − JAX| relative to the JAX chunks' spread across noises; token equality
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RAW = "/data3/woosung/models/openpi/pi0_libero/raw/pi0_libero"


def noises(n: int, s: int) -> np.ndarray:
    return np.random.default_rng(0).standard_normal((n, s, 50, 32)).astype(np.float32)


def run_torch(a: argparse.Namespace) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parent))
    import torch
    from openpi_pi0_libero import load

    d = np.load(a.inputs)
    policy, pre, post, *_ , meta = load("openpi:pi0_libero", "libero_spatial", 5, "cuda")
    if a.dtype == "fp32":
        policy.model.to(torch.float32)
        policy.config.dtype = torch.float32
    n = len(d["prompt"])
    nz = noises(n, a.n_noise)
    preds = np.zeros((n, a.n_noise, 50, 7), np.float32)
    toks = []
    for i in range(n):
        batch = {"observation.images.image": torch.from_numpy(d["image"][i]).permute(2, 0, 1)[None].float() / 255,
                 "observation.images.image2": torch.from_numpy(d["wrist"][i]).permute(2, 0, 1)[None].float() / 255,
                 "observation.state": torch.from_numpy(d["state"][i])[None].float(), "task": [str(d["prompt"][i])]}
        b = pre(batch)
        toks.append(b["observation.language.tokens"][0][b["observation.language.attention_mask"][0]].cpu().numpy())
        for k in range(a.n_noise):
            with torch.inference_mode():
                x = policy.predict_action_chunk(b, noise=torch.from_numpy(nz[i, k : k + 1]).cuda())
            preds[i, k] = post(x[0].float().cpu()).numpy()
    width = max(len(t) for t in toks)
    tok_arr = np.full((n, width), -1, np.int64)
    for i, t in enumerate(toks):
        tok_arr[i, : len(t)] = t
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"torch_{a.dtype}.npz", preds=preds, tokens=tok_arr)
    print("saved", out / f"torch_{a.dtype}.npz", meta.get("n_keys"))


def run_jax(a: argparse.Namespace) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    from openpi.policies import policy_config
    from openpi.training import config as _config

    t0 = time.time()
    d = np.load(a.inputs)
    policy = policy_config.create_trained_policy(_config.get_config("pi0_libero"), RAW)
    print(f"loaded {time.time() - t0:.0f}s", flush=True)
    n = len(d["prompt"])
    nz = noises(n, a.n_noise)
    preds = np.zeros((n, a.n_noise, 50, 7), np.float32)
    toks = []
    for i in range(n):
        obs = {"observation/image": d["image"][i], "observation/wrist_image": d["wrist"][i],
               "observation/state": d["state"][i].astype(np.float64), "prompt": str(d["prompt"][i])}
        tin = policy._input_transform(dict(obs))  # noqa: SLF001
        toks.append(np.asarray(tin["tokenized_prompt"])[np.asarray(tin["tokenized_prompt_mask"])])
        for k in range(a.n_noise):
            preds[i, k] = policy.infer(dict(obs), noise=nz[i, k])["actions"][:50, :7]
        print(f"{i + 1}/{n} {time.time() - t0:.0f}s", flush=True)
    width = max(len(t) for t in toks)
    tok_arr = np.full((n, width), -1, np.int64)
    for i, t in enumerate(toks):
        tok_arr[i, : len(t)] = t
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "jax_preds.npz", preds=preds, tokens=tok_arr)
    print("saved", out / "jax_preds.npz")


def compare(a: argparse.Namespace) -> None:
    out = Path(a.out)
    j = np.load(out / "jax_preds.npz")
    pj = j["preds"]
    np.set_printoptions(precision=5, suppress=True, linewidth=150)
    spread = pj.std(axis=1, keepdims=True)
    print(f"JAX spread across noises (mean per dim): {spread.mean(axis=(0, 1, 2))}")
    for f in sorted(out.glob("torch_*.npz")):
        t = np.load(f)
        pt = t["preds"]
        for name, sl in (("first 5 (executed)", slice(0, 5)), ("all 50", slice(0, 50))):
            err = np.abs(pt[:, :, sl] - pj[:, :, sl])
            print(f"{f.stem} {name}: mean |torch − JAX| per dim {err.mean(axis=(0, 1, 2))}, max {err.max():.4f}")
            print(f"  error / spread: {err.mean(axis=(0, 1, 2)) / spread[:, :, sl].mean(axis=(0, 1, 2))}")
        w = min(t["tokens"].shape[1], j["tokens"].shape[1])
        print(f"  gripper sign agreement {(np.sign(pt[..., 6]) == np.sign(pj[..., 6])).mean():.4f}; tokens equal "
              f"{bool((t['tokens'][:, :w] == j['tokens'][:, :w]).all() and t['tokens'].shape == j['tokens'].shape)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["torch", "jax", "compare"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--inputs", default="/data0/woosung/outputs/VLA-MI/circuit_tracing/phase29/parity/parity_inputs.npz")
    ap.add_argument("--n-noise", type=int, default=3)
    ap.add_argument("--gpu", type=int, default=7)
    ap.add_argument("--dtype", default="bf16")
    a = ap.parse_args()
    {"torch": run_torch, "jax": run_jax, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    main()
