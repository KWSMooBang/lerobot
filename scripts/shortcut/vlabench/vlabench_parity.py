"""T089 parity between the converted lerobot PI05Policy and the fork's JAX policy (vlabench_parity_jax.py).

  dump    (overlay venv, CPU): first frames of episodes 0..n-1 of every task (track 1) + chunk noises
  torch   (overlay venv, GPU): VLABenchPi05.act on the dump -> torch_<dtype>.npz (absolute actions, tokens)
  compare: per-dim error of torch vs JAX relative to the JAX chunks' spread across noises
"""

from __future__ import annotations

import argparse
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vlabench_common as vc  # noqa: E402


def dump(a: argparse.Namespace) -> None:
    from vlabench_policy import model_state

    cfgs = vc.track_configs()
    rec: dict[str, list] = {k: [] for k in ("image", "second_image", "wrist", "state", "prompt", "task")}
    for task in vc.TASKS:
        for ep in range(a.n_ep):
            cfg = cfgs[task][ep]
            env = vc.make_env(task, cfg)
            (img, sec, wr), ee = vc.observe(env)
            env.close()
            for k, v in zip(("image", "second_image", "wrist"), (img, sec, wr), strict=True):
                rec[k].append(v)
            rec["state"].append(model_state(ee))
            rec["prompt"].append(vc.instruction(cfg))
            rec["task"].append(task)
            print(task, ep, rec["prompt"][-1], np.round(rec["state"][-1], 3), flush=True)
    n = len(rec["prompt"])
    g = torch.Generator().manual_seed(0)
    noise = torch.randn(n, a.n_noise, 10, 32, generator=g).numpy()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "parity_inputs.npz", **{k: np.asarray(v) for k, v in rec.items()}, noise=noise)
    print("saved", out / "parity_inputs.npz", {k: np.asarray(v).shape for k, v in rec.items()})


def run_torch(a: argparse.Namespace) -> None:
    from vlabench_policy import VLABenchPi05, prompt_ids

    d = np.load(Path(a.out) / "parity_inputs.npz")
    with ExitStack() as stack:
        vc.gpu_lock(stack, a.gpu)
        pol = VLABenchPi05("primitive", "cuda", a.dtype)
        n, s = d["noise"].shape[:2]
        preds = np.zeros((n, s, 10, 7), np.float32)
        toks = []
        for i in range(n):
            imgs = (d["image"][i], d["second_image"][i], d["wrist"][i])
            ids, mask = prompt_ids(pol.tokenizer, str(d["prompt"][i]))
            toks.append(ids[mask].numpy())
            for k in range(s):
                preds[i, k] = pol.act(imgs, d["state"][i], str(d["prompt"][i]), noise=torch.from_numpy(d["noise"][i, k:k + 1]))[0]
    width = max(len(t) for t in toks)
    tok = np.full((n, width), -1, np.int64)
    for i, t in enumerate(toks):
        tok[i, : len(t)] = t
    np.savez(Path(a.out) / f"torch_{a.dtype}.npz", preds=preds, tokens=tok)
    print("saved", Path(a.out) / f"torch_{a.dtype}.npz")


def compare(a: argparse.Namespace) -> None:
    out = Path(a.out)
    d = np.load(out / "parity_inputs.npz")
    j = np.load(out / "jax_preds.npz")
    for f in sorted(out.glob("torch_*.npz")):
        t = np.load(f)
        tok_ok = np.array_equal(t["tokens"], j["tokens"]) if t["tokens"].shape == j["tokens"].shape else False
        pj, pt = j["preds"], t["preds"]
        err = np.abs(pt - pj)  # (n, s, 10, 7)
        spread = pj.std(axis=1, keepdims=True)  # across noises
        print(f"== {f.name}  tokens equal: {tok_ok}")
        print("  mean |torch - jax| per dim :", np.round(err.mean(axis=(0, 1, 2)), 5))
        print("  max  |torch - jax| per dim :", np.round(err.max(axis=(0, 1, 2)), 5))
        print("  JAX spread across noises   :", np.round(spread.mean(axis=(0, 1, 2)), 5))
        print("  gripper open agreement     :", float(np.mean((pt[..., 6] >= 0.1) == (pj[..., 6] >= 0.1))))
        for task in dict.fromkeys(d["task"]):
            m = d["task"] == task
            print(f"   {task:22s} pos err {err[m][..., :3].mean():.5f}  rot err {err[m][..., 3:6].mean():.5f}  "
                  f"grip err {err[m][..., 6].mean():.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("dump")
    p.add_argument("--out", required=True)
    p.add_argument("--n-ep", type=int, default=2)
    p.add_argument("--n-noise", type=int, default=3)
    p = sub.add_parser("torch")
    p.add_argument("--out", required=True)
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    p = sub.add_parser("compare")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"dump": dump, "torch": run_torch, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    main()
