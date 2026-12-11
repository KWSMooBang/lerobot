"""Circuit tracing T084 (#19): closed-loop — instruction guidance that needs no oracle.

T072 amplified the given instruction B against the scene's *original* instruction A (v_B + (α − 1)(v_B − v_A) at
image-token values) and turned ignored swaps into followed ones — but A is the answer the policy should not need.
Here the reference is one a deployed policy has:
  blank : the prompt with an empty instruction ("Task: ,")
  avg   : the mean of the suite's 10 training instructions' keys/values (one batched source pass)
  near  : per call and sample, the training instruction whose wrist values (patch layers) are closest to the given
          one's, the given sentence itself excluded (added after the open-loop alignment: blank / avg directions
          are nearly orthogonal to the oracle one when B and A differ by one word)
  ora   : A itself (T072's oracle), for comparison at the same site
  rot   : the blank change turned by a fixed random rotation of the head space (same per-token size; control)
Sites: W = wrist-camera tokens (cam2) × VLM layers 12–14 (where the action expert reads the instruction, T076–T080);
I = all image tokens × all 18 layers (T072's site). Values only (part "v"), or keys and values with the suffix
"kv" (the site of the training-free write-back of arXiv 2612.14234); coef c = 1 − α.
Sets: "swap" = T072's ignored swaps (P1 follow ≤ 3/10; outcome follow / shortcut / fail); "normal" = the same
scenes with their own instruction (C0; success = harm check).

Usage: python phase24_guide.py --out <dir> --gpu 0 [--per-gpu 3] [--conds blankW4,avgW4] [--sets swap,normal]
       python phase24_guide.py --summarize <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from queue import Queue

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sae"))

from collect import gpu_lock  # noqa: E402

SUITE = {"goal": "libero_goal", "spatial": "libero_spatial"}
# T072 (phase12_amp.GROUPS): ignored swaps in P1 (follow ≤ 3/10)
GROUPS = [("spatial", "C4-a", [0, 2, 4, 8]), ("spatial", "C5-b", [0, 8]), ("goal", "C4-a", [0, 3]),
          ("goal", "C5-a", [1, 9])]
SITES = {"W": {"layers": [12, 13, 14], "region": "cam2"}, "I": {"layers": list(range(18)), "region": "img"}}
NORMAL_CONDS = ("none", "blankW4", "avgW4", "blankW2", "avgW2", "nearW4", "nearW2")  # harm check on the scenes' own instructions
T072_AMP = "/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase12/amp"


def instr_set(suite: str) -> list[dict]:
    return json.loads((HERE.parent / "instructions" / f"{suite}.json").read_text())["tasks"]


def cond_kv(cond: str) -> tuple[str, dict]:
    m = re.fullmatch(r"(blank|avg|near|ora|rot)([WI])([0-9.]+)(kv)?", cond)
    assert m, cond
    ref, site, al = m.group(1), m.group(2), float(m.group(3))
    kv = {**SITES[site], "part": m.group(4) or "v", "coef": 1.0 - al}
    if ref == "rot":
        kv["rotate"] = 0
    if ref == "near":
        kv["pick"] = "nearest"
    return ("blank" if ref == "rot" else ref), kv


def source_of(ref: str, suite: str, orig: str) -> str | list[str]:
    if ref == "blank":
        return ""
    if ref in ("avg", "near"):
        return [t["original"] for t in instr_set(suite)]
    return orig  # ora


def build_jobs(conds: list[str], sets: list[str], episodes: int) -> list[dict]:
    jobs = []
    for cond in conds:
        if cond != "none":
            ref, kv = cond_kv(cond)
        for s, vid, tasks in GROUPS:
            suite = SUITE[s]
            info = {t["task_id"]: t for t in instr_set(suite)}
            if "swap" in sets and cond != "none":
                # source_map is keyed by the given sentence: two tasks with the same swapped sentence but different
                # originals (Spatial C4-a tasks 0 and 8) need separate jobs when the source depends on the original
                chunks: list[list[tuple[int, str, str]]] = []
                for t in tasks:
                    ins = next(w["instruction"] for w in info[t]["swaps"] if w["id"] == vid)
                    key = ins if ref == "ora" else None
                    ch = next((c for c in chunks if key is None or all(ins != x[1] for x in c)), None)
                    if ch is None:
                        chunks.append(ch := [])
                    ch.append((t, ins, info[t]["original"]))
                for ch in chunks:
                    ts = [x[0] for x in ch]
                    tag = "" if len(chunks) == 1 else "_t" + "-".join(map(str, ts))
                    spec = {"source_map": {ins: source_of(ref, suite, orig) for _, ins, orig in ch}, "kv": [kv]}
                    jobs.append(dict(name=f"swap_{s}_{vid}{tag}_{cond}", set="swap", cond=cond, suite=suite,
                                     condition=vid.split("-")[0], variant=vid, tasks=ts, episodes=episodes,
                                     spec=spec))
        if "normal" in sets and cond in NORMAL_CONDS:
            for s in SUITE:
                suite = SUITE[s]
                info = {t["task_id"]: t for t in instr_set(suite)}
                ts = sorted({t for g, _, tt in GROUPS if g == s for t in tt})
                spec = None if cond == "none" else {
                    "source_map": {info[t]["original"]: source_of(ref, suite, info[t]["original"]) for t in ts},
                    "kv": [kv]}
                jobs.append(dict(name=f"normal_{s}_{cond}", set="normal", cond=cond, suite=suite, condition="C0",
                                 variant=None, tasks=ts, episodes=episodes, spec=spec))
    return jobs


def cmd_of(job: dict, out: Path, max_steps: int | None) -> list[str]:
    c = [sys.executable, str(HERE.parent / "run_eval.py"), "--policy", "pi05", "--suite", job["suite"],
         "--condition", job["condition"], "--instr-set", str(HERE.parent / "instructions" / f"{job['suite']}.json"),
         "--tasks", ",".join(map(str, job["tasks"])), "--episodes", str(job["episodes"]), "--video", "first:1",
         "--out", str(out)]
    if job["variant"]:
        c += ["--variants", job["variant"]]
    if max_steps:
        c += ["--max-steps", str(max_steps)]
    return c


def n_done(out: Path) -> int:
    ep = out / "episodes.jsonl"
    return sum(1 for _ in ep.open()) if ep.exists() else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--per-gpu", type=int, default=3)
    ap.add_argument("--conds", default="blankW4,avgW4,oraW4,rotW4,none,blankW2,avgW2,blankI2,blankI2kv",
                    help="queue order")
    ap.add_argument("--sets", default="swap,normal")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=None, help="smoke")
    ap.add_argument("--only", default="", help="comma list of job names")
    a = ap.parse_args()
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs(a.conds.split(","), a.sets.split(","), a.episodes)
    # "none" (no patch) only matters for the normal set: the swap baseline is T072's α = 1
    jobs = [j for j in jobs if not a.only or j["name"] in a.only.split(",")]
    q: Queue = Queue()
    for j in jobs:
        if n_done(root / j["name"]) >= len(j["tasks"]) * j["episodes"]:
            print(f"[skip] {j['name']}", flush=True)
        else:
            q.put(j)
    lock = threading.Lock()
    base = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), MUJOCO_EGL_DEVICE_ID=str(a.gpu))

    def worker() -> None:
        while True:
            try:
                job = q.get_nowait()
            except Exception:
                return
            jd = root / job["name"]
            jd.mkdir(parents=True, exist_ok=True)
            env = dict(base)
            env.pop("SC_PATCH", None)
            if job["spec"] is not None:
                env["SC_PATCH"] = json.dumps(job["spec"])
                env["SC_PATCH_LOG"] = str(jd / "patch_log.json")
            (jd / "job.json").write_text(json.dumps(job, indent=1))
            t0 = time.time()
            with open(jd / "run.log", "a") as f:
                rc = subprocess.call(cmd_of(job, jd, a.max_steps), env=env, stdout=f, stderr=subprocess.STDOUT)
            with lock:
                print(f"[{'ok' if rc == 0 else f'FAIL rc={rc}'}] {job['name']} {time.time() - t0:.0f}s", flush=True)

    with ExitStack() as stack:
        gpu_lock(stack, [a.gpu], allow_any=True)  # GPU 0: explicit instruction for this task
        ts = [threading.Thread(target=worker) for _ in range(a.per_gpu)]
        for t in ts:
            t.start()
            time.sleep(30)  # stagger model loads
        for t in ts:
            t.join()
    summarize(root)


def summarize(out: Path) -> None:
    import pandas as pd

    rows = []
    for jd in sorted(p for p in out.iterdir() if (p / "episodes.jsonl").exists()):
        job = json.loads((jd / "job.json").read_text())
        for line in (jd / "episodes.jsonl").read_text().splitlines():
            e = json.loads(line)
            if job["set"] == "swap":
                cls = "follow" if e["success_new"] else ("shortcut" if e["success_orig"] else "fail")
            else:
                cls = "success" if e["success_orig"] else "fail"
            rows.append(dict(set=job["set"], cond=job["cond"], suite=job["suite"], variant=job["variant"],
                             task_id=e["task_id"], init=e["init_idx"], cls=cls, instruction=e["instruction"]))
    # T072 baseline (α = 1: coef 0 through the same code path) and oracle at the all-image site (α = 2, 4)
    t072 = Path(T072_AMP)
    if t072.exists():
        for jd in sorted(p for p in t072.iterdir() if (p / "episodes.jsonl").exists()):
            job = json.loads((jd / "job.json").read_text())
            al = re.search(r"_a([0-9.]+)$", job["name"]).group(1)
            cond = {"1": "base(T072)", "2": "oraI2(T072)", "4": "oraI4(T072)"}[al]
            src_map = job["spec"]["source_map"]
            for line in (jd / "episodes.jsonl").read_text().splitlines():
                e = json.loads(line)
                if al != "1" and src_map.get(e["instruction"]) != e["original_instruction"]:
                    continue  # amplified against another task's original (T072 drops these)
                cls = "follow" if e["success_new"] else ("shortcut" if e["success_orig"] else "fail")
                rows.append(dict(set="swap", cond=cond, suite=job["suite"], variant=job["variant"],
                                 task_id=e["task_id"], init=e["init_idx"], cls=cls, instruction=e["instruction"]))
    df = pd.DataFrame(rows)
    df.to_csv(out / "episodes.csv", index=False)
    for st, sub in df.groupby("set"):
        t = sub.groupby("cond").cls.value_counts().unstack(fill_value=0)
        t["n"] = t.sum(1)
        t.to_csv(out / f"summary_{st}.csv")
        print(f"== {st}\n{t.to_string()}")
        t2 = sub.groupby(["suite", "variant", "task_id", "cond"] if st == "swap" else ["suite", "task_id", "cond"],
                         dropna=False).cls.value_counts().unstack(fill_value=0)
        t2.to_csv(out / f"by_task_{st}.csv")
    sizes = []
    for jd in sorted(out.iterdir()):
        if (jd / "patch_log.json").exists():
            lg = json.loads((jd / "patch_log.json").read_text())
            for k, v in lg["stats"].items():
                if k.startswith("kv") and v.get("n_pos"):
                    sizes.append(dict(job=jd.name, key=k, key_diff_per_pos=v["diff_norm"] / v["n_pos"]))
    if sizes:
        pd.DataFrame(sizes).to_csv(out / "patch_sizes.csv", index=False)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--summarize":
        summarize(Path(sys.argv[2]))
    else:
        main()
