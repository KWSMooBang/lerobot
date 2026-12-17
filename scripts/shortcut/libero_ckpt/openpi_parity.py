"""T090 parity: openpi's own JAX policy (config pi05_libero, gs://…/pi05_libero) vs our lerobot port
(openpi_libero.py) on the same LIBERO observations and flow-matching noise.

  dump    (lerobot venv, CPU): policy-call frames from run_eval SC_WIRE files (images as the env processor gave
          them: 256x256, already rotated 180°) + chunk noises -> parity_inputs.npz (images PIL-resized to 224 like
          openpi_client, so both sides get identical uint8 inputs)
  torch   (lerobot venv, GPU): our port -> torch_<dtype>.npz
  jax     (openpi env, GPU):   openpi_parity.py jax … (policy_config.create_trained_policy + infer(noise=…))
  compare: per-dim error of torch vs JAX relative to the JAX chunks' spread across noises; token equality
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OPENPI_CKPT = "/data0/woosung/pi05_libero_openpi/raw/pi05_libero"


def dump(a: argparse.Namespace) -> None:
    sys.path.insert(0, str(HERE.parent / "vlabench"))
    import json

    from vlabench_policy import resize_224

    rng = np.random.default_rng(0)
    files = sorted(glob.glob(f"{a.wire_root}/**/wire/**/*.npz", recursive=True))
    eps = {}
    for line in open(Path(a.wire_root) / "episodes.jsonl"):
        e = json.loads(line)
        eps[Path(e["steps_file"]).name.replace(".npz", "")] = e["instruction"]
    rec = {"image": [], "wrist": [], "state": [], "prompt": []}
    for f in files:
        d = np.load(f)
        name = Path(f).stem
        idx = sorted(set(np.linspace(0, len(d["t"]) - 1, a.per_episode).round().astype(int)))
        for i in idx:
            rec["image"].append(resize_224(d["image"][i]))
            rec["wrist"].append(resize_224(d["image2"][i]))
            rec["state"].append(d["state"][i])
            rec["prompt"].append(eps[name])
    n = len(rec["prompt"])
    noise = rng.standard_normal((n, a.n_noise, 10, 32)).astype(np.float32)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "parity_inputs.npz", **{k: np.asarray(v) for k, v in rec.items()}, noise=noise)
    print(f"{n} frames × {a.n_noise} noises -> {out / 'parity_inputs.npz'}")


def run_torch(a: argparse.Namespace) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parent))
    import torch
    from openpi_libero import OpenpiPost, OpenpiPre, make_config, norm_stats

    from common import load_tokenizer
    from vlabench_policy import load_policy

    d = np.load(Path(a.out) / "parity_inputs.npz")
    cfg = make_config("cuda")
    if a.dtype == "fp32":
        cfg.dtype = torch.float32
    policy, _ = load_policy("/data0/woosung/pi05_libero_openpi/torch", "cuda", a.dtype, cfg=cfg)
    tok = load_tokenizer()
    pre, post = OpenpiPre(tok, "cuda"), OpenpiPost(norm_stats())
    n, s = d["noise"].shape[:2]
    preds = np.zeros((n, s, 10, 7), np.float32)
    toks = []
    for i in range(n):
        batch = {"observation.images.image": torch.from_numpy(d["image"][i]).permute(2, 0, 1)[None].float() / 255,
                 "observation.images.image2": torch.from_numpy(d["wrist"][i]).permute(2, 0, 1)[None].float() / 255,
                 "observation.state": torch.from_numpy(d["state"][i])[None].float(), "task": [str(d["prompt"][i])]}
        b = pre(batch)
        toks.append(b["observation.language.tokens"][0][b["observation.language.attention_mask"][0]].cpu().numpy())
        for k in range(s):
            with torch.inference_mode():
                x = policy.predict_action_chunk(b, noise=torch.from_numpy(d["noise"][i, k:k + 1]).cuda())
            preds[i, k] = post(x[0, :, :7].float().cpu()).numpy()
    width = max(len(t) for t in toks)
    tok_arr = np.full((n, width), -1, np.int64)
    for i, t in enumerate(toks):
        tok_arr[i, : len(t)] = t
    np.savez(Path(a.out) / f"torch_{a.dtype}.npz", preds=preds, tokens=tok_arr)
    print("saved", Path(a.out) / f"torch_{a.dtype}.npz")


def run_jax(a: argparse.Namespace) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    from openpi.policies import policy_config
    from openpi.training import config as _config

    t0 = time.time()
    d = np.load(Path(a.out) / "parity_inputs.npz")
    policy = policy_config.create_trained_policy(_config.get_config("pi05_libero"), OPENPI_CKPT)
    print(f"loaded {time.time() - t0:.0f}s", flush=True)
    n, s = d["noise"].shape[:2]
    preds = np.zeros((n, s, 10, 7), np.float32)
    toks = []
    for i in range(n):
        obs = {"observation/image": d["image"][i], "observation/wrist_image": d["wrist"][i],
               "observation/state": d["state"][i].astype(np.float64), "prompt": str(d["prompt"][i])}
        tin = policy._input_transform(dict(obs))  # noqa: SLF001
        toks.append(np.asarray(tin["tokenized_prompt"])[np.asarray(tin["tokenized_prompt_mask"])])
        for k in range(s):
            preds[i, k] = policy.infer(dict(obs), noise=d["noise"][i, k])["actions"][:10, :7]
        print(f"{i + 1}/{n} {time.time() - t0:.0f}s", flush=True)
    width = max(len(t) for t in toks)
    tok_arr = np.full((n, width), -1, np.int64)
    for i, t in enumerate(toks):
        tok_arr[i, : len(t)] = t
    np.savez(Path(a.out) / "jax_preds.npz", preds=preds, tokens=tok_arr)
    print("saved", Path(a.out) / "jax_preds.npz")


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
        err = np.abs(pt - pj)
        w = min(t["tokens"].shape[1], j["tokens"].shape[1])
        print(f"{f.stem}: mean |torch − JAX| per dim {err.mean(axis=(0, 1, 2))}, max {err.max():.4f}")
        print(f"  error / spread (per dim): {(err.mean(axis=(0, 1, 2)) / spread.mean(axis=(0, 1, 2)))}")
        print(f"  gripper sign agreement {(np.sign(pt[..., 6]) == np.sign(pj[..., 6])).mean():.4f}; "
              f"tokens equal {bool((t['tokens'][:, :w] == j['tokens'][:, :w]).all() and t['tokens'].shape == j['tokens'].shape)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["dump", "torch", "jax", "compare"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--wire-root", default=None)
    ap.add_argument("--per-episode", type=int, default=3)
    ap.add_argument("--n-noise", type=int, default=3)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--dtype", default="bf16")
    a = ap.parse_args()
    {"dump": dump, "torch": run_torch, "jax": run_jax, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    main()
