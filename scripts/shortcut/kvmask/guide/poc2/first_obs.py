"""First observation (t = 0, wire format) of every PoC v2 episode of the given blocks, as the worker builds it
(sim.make_env + env.reset(init, episode seed) + robosuite_obs_to_wire; fresh env, no in-env history).
Run in the benchmark's venv with its root:
  PRO: /data3/woosung/envs/libero_pro/libero_pro/bin/python first_obs.py --blocks PP-S,... --root <pro root> --out x.npz
  CF:  /data3/woosung/envs/libero_cf/libero_cf/bin/python first_obs.py --blocks CF-S,... --root <cf root> --out y.npz
Output: block, task, init (N,), image, image2 (N, H, W, 3) uint8, state (N, 8), instruction (N,)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SHORTCUT = HERE.parents[2]
sys.path.insert(0, str(SHORTCUT))

from common import episode_seed  # noqa: E402

from bench.core.client import robosuite_obs_to_wire  # noqa: E402
from bench.libero_pro import sim  # noqa: E402
from bench.libero_pro.block_adapter import block_entry, load_block  # noqa: E402
from bench.libero_pro.worker import AGENT, WRIST  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--hw", type=int, default=256)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    want = set(a.blocks.split(","))
    man = [m for m in json.load(open(HERE / "manifest.json")) if m["block"] in want]
    out: dict = {k: [] for k in ("block", "task", "init", "image", "image2", "state", "instruction")}
    for m in man:
        blk = load_block(m["block"])
        task = next(t for t in blk["tasks"] if int(t["index"]) == m["task"])
        e = block_entry(Path(a.root), blk, task)
        env = sim.make_env(e, "libero", a.hw)
        for i in m["inits"]:
            w = robosuite_obs_to_wire(env.reset(i, episode_seed(a.seed, 0, m["task"], i)), AGENT, WRIST)
            for k, v in (("block", m["block"]), ("task", m["task"]), ("init", i), ("image", w["image"]),
                         ("image2", w["image2"]), ("state", w["state"]), ("instruction", e["instruction_given"])):
                out[k].append(v)
        env.close()
        print(m["block"], m["task"], len(m["inits"]), flush=True)
    np.savez_compressed(a.out, **{k: np.array(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
