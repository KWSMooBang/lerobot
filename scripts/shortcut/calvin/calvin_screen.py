"""Open-loop layer screen for CALVIN task pairs (T088 item 2; counterpart of phase26_screen.py).

For a pair (A, B) in one condition: roll out A's own instruction (trial-0 noise, no patch) and keep the frames of
chunk calls --calls (default 0, 3, 6, 9; calls after A is solved are dropped). On those frames, with one fixed
noise, compute the normalized 5x7 action chunk for A's instruction (a_A), B's instruction (a_B) and A's
instruction with B's instruction as patch source (a_X) under every condition:
    proj = <a_X - a_A, a_B - a_A> / ||a_B - a_A||^2      (0 = A, 1 = B)
Conditions (kv patches, patch_hooks): per region (img, cam2, cam1) one layer alone, all but one layer, layers >= l,
layers <= l, and the T087 windows 8-15, 8-14, 9-14, 12-14; plus all layers per region and kv_text.

  python calvin_screen.py run --root DIR --gpu 0 [--pairs ...] [--families ...]
  python calvin_screen.py summarize --root DIR
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "circuit"))
import calvin_common as cc  # noqa: E402

L = 18
WINDOWS = {"8-15": range(8, 16), "8-14": range(8, 15), "9-14": range(9, 15), "12-14": range(12, 15)}


def conditions() -> dict[str, dict[str, Any]]:
    c: dict[str, dict[str, Any]] = {"text_all": {"layers": list(range(L)), "region": "text"}}
    for r in ("img", "cam2", "cam1"):
        c[f"{r}_all"] = {"layers": list(range(L)), "region": r}
        for w, ls in WINDOWS.items():
            c[f"{r}_w{w}"] = {"layers": list(ls), "region": r}
        for l in range(L):
            c[f"{r}_one{l}"] = {"layers": [l], "region": r}
            c[f"{r}_drop{l}"] = {"layers": [k for k in range(L) if k != l], "region": r}
            if l > 0:
                c[f"{r}_ge{l}"] = {"layers": list(range(l, L)), "region": r}
            if l < L - 1:
                c[f"{r}_le{l}"] = {"layers": list(range(l + 1)), "region": r}
    return c


def frames_of(pol: Any, env: Any, oracle: Any, cond: str, text: str, task: str, calls: list[int],
              max_steps: int) -> list[tuple[np.ndarray, np.ndarray]]:
    from calvin_policy import CHUNK
    from calvin_single import COND_SEED, CONDS

    robot_obs, scene_obs = cc.initial_state(CONDS[cond])
    obs = env.reset(robot_obs=robot_obs, scene_obs=scene_obs)
    start = env.get_info()
    keep, plan, n_chunk = [], [], 0
    for _ in range(max_steps):
        static, wrist = cc.obs_images(obs)
        if not plan:
            if n_chunk in calls:
                keep.append((static, wrist))
            if n_chunk >= max(calls):
                break
            g = torch.Generator().manual_seed(COND_SEED[cond] * 10**6 + n_chunk)
            plan = list(pol.act(static, wrist, text, noise=torch.randn(1, CHUNK, 32, generator=g))[0])
            n_chunk += 1
        obs, _, _, info = env.step(plan.pop(0))
        if cc.solved(oracle, start, info, task):
            break
    return keep


def raw_chunk(pol: Any, frames: list, text: str, noise: torch.Tensor) -> np.ndarray:
    from calvin_policy import ACTION_DIM, IMAGE_KEYS, prompt_ids, resize_224

    n = len(frames)
    ids, mask = prompt_ids(pol.tokenizer, text)
    b = {
        IMAGE_KEYS[0]: torch.stack([resize_224(f[0]) for f in frames]).to(pol.device),
        IMAGE_KEYS[1]: torch.stack([resize_224(f[1]) for f in frames]).to(pol.device),
        "observation.language.tokens": ids[None].expand(n, -1).to(pol.device),
        "observation.language.attention_mask": mask[None].expand(n, -1).to(pol.device),
    }
    with torch.no_grad():
        a = pol.policy.predict_action_chunk(b, noise=noise.expand(n, -1, -1))
    return a.float().cpu().numpy()[..., :ACTION_DIM]


def run(a: argparse.Namespace) -> None:
    import functools

    import common
    import pandas as pd
    import patch_hooks

    common.load_tokenizer = functools.cache(common.load_tokenizer)  # attach_patch loads it on every call

    root = Path(a.root)
    out = root / "screen"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(root / "pairs.csv")
    if a.families:
        df = df[df.family.isin(a.families.split(","))]
    if a.pairs:
        df = df[df.id.isin(a.pairs.split(","))]
    conds = conditions()
    calls = [int(x) for x in a.calls.split(",")]
    with ExitStack() as stack:
        cc.gpu_lock(stack, a.gpu)
        from calvin_policy import CHUNK, CalvinPi05

        pol = CalvinPi05(a.ckpt, a.device)
        env = cc.make_env("D")
        oracle = cc.task_oracle()
        noise = torch.randn(1, CHUNK, 32, generator=torch.Generator().manual_seed(12345))
        frame_cache: dict[tuple[str, str], list] = {}
        for _, p in df.iterrows():
            path = out / f"{p.id}.json"
            if path.exists():
                continue
            t0 = time.time()
            key = (p.cond, p.a)
            if key not in frame_cache:
                frame_cache[key] = frames_of(pol, env, oracle, p.cond, p.a_text, p.a, calls, a.max_steps)
            frames = frame_cache[key]
            aA = raw_chunk(pol, frames, p.a_text, noise)
            aB = raw_chunk(pol, frames, p.b_text, noise)
            d = (aB - aA).reshape(len(frames), -1)
            den = (d**2).sum(1)
            res = {"pair": p.id, "n_frames": len(frames), "dist_ab": np.sqrt(den).tolist(), "proj": {}}
            for name, kv in conds.items():
                if a.conds and name not in a.conds.split(","):
                    continue
                patch_hooks.attach_patch(pol.policy, {"source_map": {p.a_text: p.b_text}, "kv": [kv]})
                try:
                    aX = raw_chunk(pol, frames, p.a_text, noise)
                finally:
                    patch_hooks.detach_patch(pol.policy)
                num = ((aX - aA).reshape(len(frames), -1) * d).sum(1)
                res["proj"][name] = (num / den).tolist()
            path.write_text(json.dumps(res))
            print(f"[ok] {p.id} {len(frames)} frames {time.time() - t0:.0f}s", flush=True)


def summarize(a: argparse.Namespace) -> None:
    import pandas as pd

    root = Path(a.root)
    pairs_df = pd.read_csv(root / "pairs.csv").set_index("id")
    recs = []
    for f in sorted((root / "screen").glob("*.json")):
        r = json.loads(f.read_text())
        fam = pairs_df.loc[r["pair"]].family
        for name, v in r["proj"].items():
            recs.append({"pair": r["pair"], "family": fam, "cond": name, "proj": float(np.mean(v))})
    df = pd.DataFrame(recs)
    df.to_csv(root / "screen" / "proj_by_pair.csv", index=False)
    med = df.pivot_table(index="cond", columns="family", values="proj", aggfunc="median")
    med["all"] = df.groupby("cond").proj.median()
    med = med.round(2)
    order = ["text_all"] + [f"{r}_{s}" for r in ("img", "cam2", "cam1")
                            for s in ["all", *[f"w{w}" for w in WINDOWS]]]
    print(med.loc[[o for o in order if o in med.index]].to_string())
    for kind in ("one", "drop", "ge", "le"):
        rows = [f"{r}_{kind}{l}" for r in ("img", "cam2") for l in range(L) if f"{r}_{kind}{l}" in med.index]
        if rows:
            t = med.loc[rows, "all"].to_frame().T
            print(f"\n[{kind}] (all families, median)")
            for r in ("img", "cam2"):
                vals = [f"{med.loc[f'{r}_{kind}{l}', 'all']:.2f}" if f"{r}_{kind}{l}" in med.index else "  -  "
                        for l in range(L)]
                print(f"{r:5s}", " ".join(vals))
            del t
    (root / "screen" / "summary_median.csv").write_text(med.to_csv())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--root", required=True)
    r.add_argument("--ckpt", default="sft")
    r.add_argument("--gpu", type=int, default=0)
    r.add_argument("--device", default="cuda", help=argparse.SUPPRESS)
    r.add_argument("--pairs", default="")
    r.add_argument("--families", default="fixture,color,direction")
    r.add_argument("--conds", default="")
    r.add_argument("--calls", default="0,3,6,9")
    r.add_argument("--max-steps", type=int, default=480)
    s = sub.add_parser("summarize")
    s.add_argument("--root", required=True)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else summarize(a)


if __name__ == "__main__":
    main()
