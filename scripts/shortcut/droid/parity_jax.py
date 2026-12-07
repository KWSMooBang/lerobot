"""T061 parity: openpi JAX pi05_droid on the exact inputs openpi's lerobot port saw (openloop.py --parity-dump).

Runs in the openpi env (215abfb), not the lerobot venv:

    cd /data0/woosung/envs/openpi && OPENPI_DATA_HOME=/data0/woosung/envs/openpi_cache \
      XLA_PYTHON_CLIENT_MEM_FRACTION=0.6 .venv/bin/python <repo>/scripts/shortcut/droid/parity_jax.py \
      --gpu 0 --inputs <openloop out>/parity_inputs.npz --out <dir>/jax_preds.npz

Input dict = openpi examples/droid/main.py's request (images already resize_with_pad'ed to 224², uint8 HWC;
joint_position 7, gripper_position 1, prompt); noise (15, 32) per (frame, seed) = the lerobot run's noise.
Also stores the tokenized prompt (to compare the State bins).
"""

from __future__ import annotations

import argparse
import fcntl
import os
import subprocess  # nosec B404
import time
from pathlib import Path

import numpy as np

LOCK_DIR = Path("/queue/locks")
CKPT = "gs://openpi-assets/checkpoints/pi05_droid"


def gpu_lock(gpu: int):
    if not LOCK_DIR.is_dir():
        return None
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True, text=True, check=True
    ).stdout  # nosec
    uuid = dict(tuple(x.strip() for x in line.split(",")) for line in out.strip().splitlines())[str(gpu)]
    f = open(LOCK_DIR / f"{uuid}.lock", "a")  # noqa: SIM115 (held until exit)
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"GPU {gpu} lock busy, waiting ...", flush=True)
        fcntl.flock(f, fcntl.LOCK_EX)
    print(f"GPU {gpu} lock held", flush=True)
    return f


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    lock = gpu_lock(args.gpu)  # noqa: F841

    from openpi.policies import policy_config
    from openpi.shared import download
    from openpi.training import config as _config

    t0 = time.time()
    d = np.load(args.inputs)
    cfg = _config.get_config("pi05_droid")
    ckpt = download.maybe_download(CKPT)
    policy = policy_config.create_trained_policy(cfg, ckpt)
    print(f"loaded {time.time() - t0:.0f}s", flush=True)
    n, s = d["noise"].shape[:2]
    preds = np.zeros((n, s, 15, 8), np.float32)
    toks = []
    for i in range(n):
        obs = {
            "observation/exterior_image_1_left": d["base"][i],
            "observation/wrist_image_left": d["wrist"][i],
            "observation/joint_position": d["state"][i][:7].astype(np.float32),
            "observation/gripper_position": d["state"][i][7:8].astype(np.float32),
            "prompt": str(d["prompt"][i]),
        }
        tin = policy._input_transform(dict(obs))  # noqa: SLF001
        toks.append(np.asarray(tin["tokenized_prompt"])[np.asarray(tin["tokenized_prompt_mask"])])
        for k in range(s):
            preds[i, k] = policy.infer(dict(obs), noise=d["noise"][i, k])["actions"][:15, :8]
        print(f"{i + 1}/{n} {time.time() - t0:.0f}s", flush=True)
    tok = np.full((n, max(len(t) for t in toks)), -1, np.int64)
    for i, t in enumerate(toks):
        tok[i, : len(t)] = t
    np.savez_compressed(args.out, preds=preds, tokens=tok)
    print("DONE", time.time() - t0)


if __name__ == "__main__":
    main()
