"""Re-evaluate a stage-2 checkpoint on the eval stores with a chosen chunk composition (fresh-PGD source shared per
chunk): `--order store` (as the run's final eval: replay stores grouped by episode) or `--order shuffled` (seeded
permutation of each store, so a chunk mixes episodes). Writes <out>/eval_<order>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import pi05_vpd as pv  # noqa: E402
import train as tr  # noqa: E402
import train_store as ts  # noqa: E402
import vpd_store as vs  # noqa: E402


def load_run(run: Path, dev: torch.device):
    ck = torch.load(run / "ckpt.pt", map_location="cpu")
    meta = ck["meta"]
    policy, _ = tr.load_policy(str(dev))
    stack = pv.JointStack.from_pi05(policy.model, policy.config.output_features["action"].shape[0])
    layers = pv.parse_layers(pv.CONFIGS.get(meta["args"]["config"], meta["args"]["config"]))
    wrappers = pv.install(policy.model, pv.module_specs(layers), lambda sp, di, do: meta["C"][sp.name])
    with torch.no_grad():
        for n, w in wrappers.items():
            w.V.copy_(ck["V"][n])
            w.U.copy_(ck["U"][n])
    gd, mg = pv.ci_groups(wrappers)
    ci_fn = pv.PiCITransformer(gd, mg, meta["C"], pv.CIConfig(**meta["ci"])).to(dev)
    ci_fn.load_state_dict(ck["ci_fn"])
    inv_var = 1.0 / torch.tensor(meta["velocity_var"], device=dev)
    return meta, stack, wrappers, ci_fn, inv_var


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--stores", default=str(ts.STORES))
    ap.add_argument("--sets", default=",".join(ts.EVAL_SETS))
    ap.add_argument("--order", default="shuffled", choices=["store", "shuffled"])
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--eval-batch", type=int, default=64)
    ap.add_argument("--pgd-ladder", default="20,40,80,160")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device(a.device)
    meta, stack, wrappers, ci_fn, inv_var = load_run(Path(a.run), dev)
    ladder = [int(x) for x in a.pgd_ladder.split(",") if x]
    res = {}
    for s in a.sets.split(","):
        st = vs.Store(Path(a.stores) / f"{meta['args']['config']}_{s}")
        order = None if a.order == "store" else np.random.default_rng(a.seed).permutation(len(st))
        t0 = time.time()
        r = ts.eval_store(st, stack, wrappers, ci_fn, inv_var, dev, a.eval_batch, a.n, ladder, order=order)
        o = order if order is not None else np.arange(len(st))
        ep = st.meta["episode"].astype(str).to_numpy()[o[: min(len(st), a.n)]]
        r["episodes_per_chunk_mean"] = float(np.mean([len(set(ep[i : i + a.eval_batch])) for i in range(0, len(ep), a.eval_batch)]))
        r["eval_s"] = time.time() - t0
        res[s] = r
        print(f"[eval_sets/{a.order}] {s}: " + " ".join(f"{k}={v:.4g}" for k, v in r.items() if isinstance(v, float) and k.startswith(("PGD", "D_zero", "D_ci", "D_stoch", "l0/total_ae"))), flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"eval_{a.order}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
