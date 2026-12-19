"""KV-masking stage 0-a: is B's instruction *written* into the image keys/values but too weakly, or not written?

T091 pairs (phase30, official openpi pi05_libero) where the policy, given B in A's scene, does not follow B
(baseline pair_class shortcut / fail / partial). Run with B's instruction (variant <pair>) and, at every policy call,
also A's prompt as the reference; the image-token values the action expert reads become
    v_B + (α − 1)(v_B − v_A)                 amp<α>_<r>[_L<a>-<b>]   (T072 amplification, patch_hooks kv coef 1 − α)
    v_B + (α − 1)(v_B − v_A) Q               rot<α>_<r>[...]        (same per-token size, fixed random rotation Q)
α = 1 is the phase30 baseline itself (bitwise no-op, T072). Reading: amplification turning A / fail into B means B was
written but weakly (an upstream "write strength" problem the reader could also bypass); no change while the random
rotation does nothing either means B's information is absent there or the action expert lacks the motion (downstream).

Usage:
  python mt0a_amp.py run --gpu 1 --pairs class:shortcut+fail+partial --conds amp2_img,amp4_img,rot4_img
  python mt0a_amp.py summarize
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "circuit"))
sys.path.insert(0, str(HERE.parent / "sae"))

from phase26_patch import layers_of, select_pairs  # noqa: E402

P30 = Path("/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase30")
OUT = Path("/outputs/VLA-shortcut-exps/analysis/kvmask/mt0/a_amp")
CKPT = "openpi:pi05_libero"
ROT_SEED = 0


def cond_spec(cond: str, pair: dict) -> dict:
    m = re.fullmatch(r"(amp|rot)([0-9.]+)_(img|cam1|cam2)(?:_(L\d+-\d+|L\d+))?", cond)
    if not m:
        raise ValueError(f"unknown condition {cond!r}")
    kind, al, region, suf = m[1], float(m[2]), m[3], m[4] or ""
    kv = {"layers": layers_of(suf), "region": region, "part": "v", "coef": 1.0 - al}
    if kind == "rot":
        kv["rotate"] = ROT_SEED
    return {"source_map": {pair["instr_b"]: pair["instr_a"]}, "kv": [kv]}


def run(a: argparse.Namespace) -> None:
    from collect import gpu_lock
    from phase26_pairs import ckpt_args

    jobs = []
    for p in select_pairs(P30, a.pairs):
        for c in a.conds.split(","):
            jobs.append((p, c, cond_spec(c, p)))
    print(f"{len(jobs)} jobs", flush=True)
    base = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), MUJOCO_EGL_DEVICE_ID=str(a.gpu))
    base.setdefault("OMP_NUM_THREADS", "4")

    def one(job: tuple) -> None:
        p, c, spec = job
        jd = OUT / p["id"] / c
        ep = jd / "episodes.jsonl"
        if ep.exists() and len(ep.read_text().splitlines()) >= a.episodes:
            return
        jd.mkdir(parents=True, exist_ok=True)
        (jd / "job.json").write_text(json.dumps(dict(pair=p["id"], cond=c, spec=spec), indent=1))
        env = dict(base, SC_PATCH=json.dumps(spec), SC_PATCH_LOG=str(jd / "patch_log.json"))
        cmd = [sys.executable, str(HERE.parent / "run_eval.py"), "--policy", "pi05", "--suite", p["suite"],
               "--condition", "custom", "--variants-dir", str(P30 / "variants"), "--variants", p["id"],
               "--episodes", str(a.episodes), "--video", a.video, "--out", str(jd), *ckpt_args(CKPT)]
        t0 = time.time()
        with open(jd / "run.log", "a") as f:
            rc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=False).returncode
        tag = "ok" if rc == 0 else f"FAIL rc={rc}"
        print(f"[{tag}] {p['id']} {c} gpu{a.gpu} {time.time() - t0:.0f}s {time.strftime('%H:%M:%S')}", flush=True)

    with ExitStack() as stack:
        if not a.no_lock:  # 2026-12-19: the user chose to share GPU 1 with another session's locked job
            gpu_lock(stack, [a.gpu], allow_any=True)
        with ThreadPoolExecutor(a.jobs) as pool:
            list(pool.map(one, jobs))
    summarize(a)


def summarize(_a: argparse.Namespace) -> None:
    import pandas as pd

    from phase26_pairs import outcome

    pairs = pd.read_csv(P30 / "pairs.csv").set_index("id")
    bp = pd.read_csv(P30 / "baseline_pairs.csv").set_index("id")
    rows = []

    def add(pair: str, cond: str, ep: Path) -> None:
        r = dict(pairs.loc[pair], id=pair)
        for line in ep.read_text().splitlines():
            e = json.loads(line)
            rows.append(dict(pair=pair, cond=cond, suite=r["suite"], set=r["set"], cls0=bp.loc[pair, "pair_class"],
                             init=e["init_idx"], cls=outcome(e, r), grasp=e.get("first_grasp_object")))

    done = sorted({jf.parent.parent.name for jf in OUT.glob("*/*/job.json")})
    for pair in done:
        add(pair, "amp1 (baseline)", P30 / "baseline" / pair / "episodes.jsonl")
    for jf in sorted(OUT.glob("*/*/job.json")):
        job = json.loads(jf.read_text())
        if (jf.parent / "episodes.jsonl").exists():
            add(job["pair"], job["cond"], jf.parent / "episodes.jsonl")
    if not rows:
        print("no episodes yet")
        return
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "episodes.csv", index=False)
    t = df.groupby(["pair", "cond"]).cls.value_counts().unstack(fill_value=0)
    for c in ("B", "A", "other", "none"):
        if c not in t:
            t[c] = 0
    t["n"] = t[["B", "A", "other", "none"]].sum(axis=1)
    t.to_csv(OUT / "by_pair_cond.csv")
    agg = df.groupby(["set", "cls0", "cond"]).cls.value_counts(normalize=True).unstack(fill_value=0).round(3)
    agg["n_ep"] = df.groupby(["set", "cls0", "cond"]).size()
    agg.to_csv(OUT / "by_class_cond.csv")
    print(agg.to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "summarize", "specs"])
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--pairs", default="class:shortcut+fail+partial")
    ap.add_argument("--conds", default="amp2_img,amp4_img,rot4_img")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--video", default="first:1")
    ap.add_argument("--no-lock", action="store_true", help="do not take the GPU lock (share the GPU)")
    a = ap.parse_args()
    if a.cmd == "specs":
        for p in select_pairs(P30, a.pairs):
            for c in a.conds.split(","):
                print(p["id"], p["set"], c, json.dumps(cond_spec(c, p)))
        return
    {"run": run, "summarize": summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
