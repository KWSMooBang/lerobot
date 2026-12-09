"""Circuit tracing T073 (c1): open-loop test of the grasp feature bundles.

Bundles (summary_b/bundles.json, from phase13_summary.py): transcoder features whose effect toward closing is
larger at the grasp frame B (t_close − 2) than at the approach frame A (t_close − 15) in most held-out episodes.
On new grasp pairs (run_a/pairs.csv, the graph episodes excluded), with the deployed policy (bf16) and the T055
feature-edit hooks (the real MLP output is edited, the transcoder error stays in):
  ablate at B   remove the bundle's contribution (y − a·W_dec[f] where active) — does B still close?
  steer at A    action-expert features (off at A): add their mean activation at B (y + v·W_dec[f] on every
                action token); VLM features: multiply by --scale (y + (s − 1)·a·W_dec[f]) — does A close early?
each with the matched control "rand" (same coefficients along fixed random directions of the same norm).

Closing score c = mean normalised gripper action over chunk positions 0–9, same noise per pair in every condition.
Shares: ablate (c_B − c_B,edit) / (c_B − c_A); steer (c_A,edit − c_A) / (c_B − c_A).

Usage: python phase13_bundle.py --out <dir> --gpu 4 [--bundles vlm10,vlm30,...]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SHORTCUT = HERE.parent
for p in (str(HERE), str(SHORTCUT), str(SHORTCUT / "sae"), str(SHORTCUT / "train")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path("/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase13")
TC_ROOT = "/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase1/full"
GRIP, EXEC = 6, 10


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=4)
    ap.add_argument("--bundles", default="", help="names in bundles.json (default: all)")
    ap.add_argument("--scale", type=float, default=3.0)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="pi05lib")
    ap.add_argument("--out-root", default=os.environ.get("SC_OUT_ROOT", "/outputs/VLA-shortcut-exps"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    from collect import dataset_source, gpu_lock, resolve_model
    from common import load_policy
    from tc_hooks import attach_edit
    from torch.utils.data import DataLoader, Subset

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    t0 = time.time()
    bundles = json.loads((ROOT / "summary_b" / "bundles.json").read_text())
    names = args.bundles.split(",") if args.bundles else list(bundles)
    held = set(pd.read_csv(ROOT / "frames_eval.csv").ep)
    pairs = pd.read_csv(ROOT / "run_a" / "pairs.csv")
    pairs = pairs[~pairs.episode_index.isin(held)].reset_index(drop=True)
    if args.limit:
        pairs = pairs.head(args.limit)
    log(f"{len(pairs)} held-out grasp pairs; bundles {names}")
    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)  # GPU 4: explicit instruction for this task
        m = resolve_model(args.model, Path(args.out_root))
        policy, pre, *_ = load_policy("pi05", m["ckpt"], "libero_spatial", 10, "cuda", m["adapter"])
        model = policy.model
        repo, root, rev = dataset_source(Path(args.out_root))
        ds = LeRobotDataset(repo, root=root, revision=rev)
        shape = (model.config.chunk_size, model.config.max_action_dim)
        g = torch.Generator(device="cpu").manual_seed(0)
        noise_all = torch.randn((len(pairs), *shape), generator=g)
        # cache the preprocessed observations once (A and B frames)
        obs: dict[str, list] = {"A": [], "B": []}
        for fr in ("A", "B"):
            dl = DataLoader(Subset(ds, pairs[f"idx_{fr}"].astype(int).tolist()), batch_size=args.batch, num_workers=8)
            for batch in dl:
                obs[fr].append(batch)

        def run(fr: str) -> np.ndarray:
            cs, i0 = [], 0
            for batch in obs[fr]:
                nb = len(batch["episode_index"])
                with torch.inference_mode():
                    a = policy.predict_action_chunk(pre(batch), noise=noise_all[i0 : i0 + nb].cuda())
                cs.append(a[:, :EXEC, GRIP].float().mean(1).cpu().numpy())
                i0 += nb
            return np.concatenate(cs)

        res: dict[str, np.ndarray] = {"A": run("A"), "B": run("B")}
        log(f"baseline: c_A {res['A'].mean():.3f}, c_B {res['B'].mean():.3f}")
        for nm in names:
            for fr, op in (("B", "ablate"), ("A", "steer")):
                for rand in (False, True):
                    edits = []
                    for e in bundles[nm]:
                        o, v = (op, 0.0) if op == "ablate" else \
                            (("add", e["act_b"]) if e["site"].startswith("suf") else ("scale", args.scale))
                        edits.append(dict(site=e["site"], feature=e["feature"], region=e["region"], op=o, value=v,
                                          rand=rand))
                    hs: list = []
                    attach_edit(policy, {"tc_root": TC_ROOT, "edits": edits}, handles_out=hs)
                    try:
                        key = f"{nm}:{op}{'_rand' if rand else ''}"
                        res[key] = run(fr)
                    finally:
                        for h in hs[:-1]:
                            h.remove()
                        hs[-1]()
                        torch.cuda.empty_cache()
                    gap = res["B"] - res["A"]
                    eff = (res["B"] - res[key]) if fr == "B" else (res[key] - res["A"])
                    log(f"{key}: share {eff.sum() / gap.sum():.3f}")
        df = pairs[["episode_index", "suite", "task", "t_close"]].copy()
        for k_, v_ in res.items():
            df[f"c_{k_}"] = v_
        df.to_csv(out / "pairs.csv", index=False)
    summarize(out, names)
    (out / "run.json").write_text(json.dumps(dict(args=vars(args), wall_s=time.time() - t0), indent=1))


def summarize(out: Path, names: list[str] | None = None) -> None:
    df = pd.read_csv(out / "pairs.csv")
    gap = df.c_B - df.c_A
    ok = gap > 0.5
    names = names or sorted({c.split(":")[0][2:] for c in df.columns if ":" in c})
    rows = []
    for nm in names:
        r: dict[str, Any] = dict(bundle=nm, n_feat=None)
        for op, fr in (("ablate", "B"), ("steer", "A")):
            for sfx in ("", "_rand"):
                col = f"c_{nm}:{op}{sfx}"
                if col not in df:
                    continue
                eff = (df.c_B - df[col]) if fr == "B" else (df[col] - df.c_A)
                r[f"{op}{sfx}"] = float(eff[ok].sum() / gap[ok].sum())
                r[f"{op}{sfx}_flip"] = float(((df[col] < 0) != (df[f"c_{fr}"] < 0))[ok].mean())
        rows.append(r)
    try:
        b = json.loads((ROOT / "summary_b" / "bundles.json").read_text())
        for r in rows:
            r["n_feat"] = len(b.get(r["bundle"], []))
    except FileNotFoundError:
        pass
    s = pd.DataFrame(rows)
    s.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"pairs {int(ok.sum())} / {len(df)}; c_A {df.c_A.mean():.3f} c_B {df.c_B.mean():.3f}")
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--summarize":
        summarize(Path(sys.argv[2]))
    else:
        main()
