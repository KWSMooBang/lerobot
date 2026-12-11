"""Circuit tracing T080 (#15): closed-loop — does writing more destination code into the wrist tokens make a
composition sentence succeed?

T076: a composition sentence C (object of the trained task A, destination of the trained task B) succeeds when it
writes B's wrist-token value code (VLM 12–14, the action expert's KV) at ≳ 60 % of B's size. T078: what C lacks
is not the destination phrase (swapping it with B's moves 0.12) but B's object / verb-bound part — so adding
v_B − v_C also adds "B's object and verb". Here the policy runs with C (closed loop, cand31 variants) while at every
call the prefix is also run with a source sentence (patch_hooks "source_map"), and the wrist-token values at VLM
12–14 are set to
  dest β : v_C + β (v_C − v_A)   source A, coef 1 − (1 + β) = −β   (C and A share object and verb: destination only)
  B c    : v_C + c (v_B − v_C)   source B, coef c                  (B's whole wrist code: destination + its object)
  base   : coef 0 through the same code path (source A)
  rdest β: the dest β change turned by a fixed random rotation of the head space (same per-token size; control)
  away β : v_C + β (v_C − v_B)   source B, coef −β                 (less of B's code: the other direction)
Outcome per episode: new (C's goal), else A / B (that trained goal reached), other (another trained
goal), none.

Usage: python phase20_dest.py --out <dir> --gpu 0 [--cands g08,g15] [--conds base,dest1,dest3,B1] [--episodes 10]
       python phase20_dest.py --summarize <dir>
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sae"))

from collect import gpu_lock  # noqa: E402

VARIANTS_DIR = "/outputs/VLA-shortcut-exps/experiments/libero_goal_composition/_raw/variants"
CHEESE_A = "put the cream cheese in the bowl"
WINE_A = "put the wine bottle on top of the cabinet"
TASKS = ["open the middle drawer of the cabinet", "put the bowl on the stove", "put the wine bottle on top of the cabinet",
         "open the top drawer and put the bowl inside", "put the bowl on top of the cabinet",
         "push the plate to the front of the stove", "put the cream cheese in the bowl", "turn on the stove",
         "put the bowl on the plate", "put the wine bottle on the rack"]  # LIBERO-Goal task ids 0–9
# candidate: (C, A = object source, B = destination source), as in T076 / T078 (phase16 graphs1 plan)
CANDS = {
    "g08": ("put the wine bottle on the stove", WINE_A, "put the bowl on the stove"),
    "g15": ("put the wine bottle on the plate", WINE_A, "put the bowl on the plate"),
    "g10": ("put the cream cheese on the stove", CHEESE_A, "put the bowl on the stove"),
    "g26": ("put the cream cheese on the plate", CHEESE_A, "put the bowl on the plate"),
    "g16": ("put the cream cheese on top of the cabinet", CHEESE_A, "put the bowl on top of the cabinet"),
    "g25": ("put the cream cheese in front of the stove", CHEESE_A, "push the plate to the front of the stove"),
    "g11": ("put the bowl in front of the stove", "put the bowl on the stove", "push the plate to the front of the stove"),
    "g14": ("put the wine bottle in the bowl", WINE_A, "put the cream cheese in the bowl"),
}


def cond_spec(cond: str, c_: str, a_: str, b_: str, layers: list[int]) -> dict:
    m = re.fullmatch(r"(base|dest|rdest|B|away)([0-9.]*)", cond)
    assert m, cond
    kind, x = m.group(1), float(m.group(2) or 0)
    src, coef = {"base": (a_, 0.0), "dest": (a_, -x), "rdest": (a_, -x), "B": (b_, x), "away": (b_, -x)}[kind]
    kv = {"layers": layers, "region": "cam2", "part": "v", "coef": coef}
    if kind == "rdest":  # control: the dest change of the same per-token size, turned by a random rotation
        kv["rotate"] = 0
    return {"source_map": {c_: src}, "kv": [kv]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--cands", default="g08,g15,g10,g26,g25,g11")
    ap.add_argument("--conds", default="base,dest1,dest3,B1")
    ap.add_argument("--layers", default="12,13,14")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--video", default="first:1")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    layers = [int(x) for x in a.layers.split(",")]
    jobs = [(f"{g}_{cond}", g, cond_spec(cond, *CANDS[g], layers)) for g in a.cands.split(",")
            for cond in a.conds.split(",")]
    base = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), MUJOCO_EGL_DEVICE_ID=str(a.gpu))
    with ExitStack() as stack:
        gpu_lock(stack, [a.gpu], allow_any=True)  # GPU 0: explicit instruction for this task
        for name, g, spec in jobs:
            jd = out / name
            if (jd / "episodes.jsonl").exists() and \
                    len((jd / "episodes.jsonl").read_text().splitlines()) >= a.episodes:
                print(f"[dest] {name} done, skip", flush=True)
                continue
            env = dict(base, SC_PATCH=json.dumps(spec), SC_PATCH_LOG=str(jd / "patch_log.json"))
            jd.mkdir(parents=True, exist_ok=True)
            (jd / "job.json").write_text(json.dumps(dict(name=name, cand=g, spec=spec), indent=1))
            cmd = [sys.executable, str(HERE.parent / "run_eval.py"), "--policy", "pi05", "--suite", "libero_goal",
                   "--condition", "custom", "--variants-dir", VARIANTS_DIR, "--variants", g,
                   "--episodes", str(a.episodes), "--video", a.video, "--out", str(jd)]
            print(f"[dest] {name}", flush=True)
            with open(jd / "run.log", "a") as f:
                r = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=False)
            print(f"[dest] {name} exit {r.returncode}", flush=True)
    summarize(out)


def summarize(out: Path) -> None:
    """cls: new (C's goal) > A (A's trained goal reached) > B (B's) > other (another trained goal) > none."""
    rows = []
    for jd in sorted(p for p in out.iterdir() if (p / "episodes.jsonl").exists()):
        job = json.loads((jd / "job.json").read_text())
        c_, a_, b_ = CANDS[job["cand"]]
        for line in (jd / "episodes.jsonl").read_text().splitlines():
            e = json.loads(line)
            gr = ast.literal_eval(e["goals_reached"]) if isinstance(e["goals_reached"], str) else e["goals_reached"]
            hit = {TASKS[int(k[1:])] for k, v in gr.items() if v is not None}
            cls = "new" if e["success_new"] else "A" if a_ in hit else "B" if b_ in hit else \
                "other" if hit else "none"
            rows.append(dict(job=job["name"], cand=job["cand"], cond=job["name"].split("_", 1)[1],
                             init=e["init_idx"], cls=cls, t_new=e.get("t_new"), grasp=e.get("first_grasp_object"),
                             hit=" | ".join(sorted(hit)), instruction=e["instruction"]))
    df = pd.DataFrame(rows)
    df.to_csv(out / "episodes.csv", index=False)
    t = df.groupby(["cand", "cond"]).cls.value_counts().unstack(fill_value=0)
    t.to_csv(out / "by_cand.csv")
    print(t.to_string())
    print(df.groupby("cond").cls.value_counts().unstack(fill_value=0).to_string())
    g = df.groupby(["cand", "cond"]).grasp.agg(lambda x: x.value_counts().to_dict())
    print(g.to_string())


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--summarize":
        summarize(Path(sys.argv[2]))
    else:
        main()
