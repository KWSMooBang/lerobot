"""T089 parity: the VLABench openpi fork's own JAX policy (pi05_ft_vlabench_primitive) on dumped inputs.

Runs in the upstream openpi env with the fork's src first on PYTHONPATH (model code identical to upstream
except the training-only stop-gradient):

    cd /data0/woosung/envs/openpi && OPENPI_DATA_HOME=/data0/woosung/envs/openpi_cache \
      XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 \
      PYTHONPATH=/data0/woosung/vlabench_pi05/src/openpi_vlabench/src:/data0/woosung/vlabench_pi05/src/openpi_vlabench/packages/openpi-client/src \
      .venv/bin/python <repo>/scripts/shortcut/vlabench/vlabench_parity_jax.py --gpu 1 \
        --inputs <dir>/parity_inputs.npz --out <dir>/jax_preds.npz

Input dict = examples/vlabench/eval.py's request (raw 480x480 images; the policy's transforms resize them).
"""

import argparse
import fcntl
import os
import subprocess  # nosec
import time
from pathlib import Path

import numpy as np

LOCK_DIR = Path("/queue/locks")
CKPT = "/data0/woosung/vlabench_pi05/ckpt"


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
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    lock = gpu_lock(args.gpu)  # noqa: F841

    import openpi
    from openpi.policies import policy_config
    from openpi.training import config as _config

    assert "openpi_vlabench" in openpi.__file__, openpi.__file__
    t0 = time.time()
    d = np.load(args.inputs)
    cfg = _config.get_config("pi05_ft_vlabench_primitive")
    policy = policy_config.create_trained_policy(cfg, CKPT)
    print(f"loaded {time.time() - t0:.0f}s", flush=True)
    n, s = d["noise"].shape[:2]
    preds = np.zeros((n, s, 10, 7), np.float32)
    toks = []
    for i in range(n):
        obs = {
            "observation/image": d["image"][i],
            "observation/second_image": d["second_image"][i],
            "observation/wrist_image": d["wrist"][i],
            "observation/state": d["state"][i].astype(np.float64),
            "prompt": str(d["prompt"][i]),
        }
        tin = policy._input_transform(dict(obs))  # noqa: SLF001
        toks.append(np.asarray(tin["tokenized_prompt"])[np.asarray(tin["tokenized_prompt_mask"])])
        for k in range(s):
            preds[i, k] = policy.infer(dict(obs), noise=d["noise"][i, k])["actions"][:10, :7]
        print(f"{i + 1}/{n} {time.time() - t0:.0f}s", flush=True)
    width = max(len(t) for t in toks)
    tok = np.full((n, width), -1, np.int64)
    for i, t in enumerate(toks):
        tok[i, : len(t)] = t
    np.savez(args.out, preds=preds, tokens=tok)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
