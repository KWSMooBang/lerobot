"""T110 (phase 48): the T105 paper protocol for GR00T N1.7 and MolmoAct2 (official LIBERO checkpoints) — runner.

Stage 1 (this file, before the protocol's patch conditions): reproduction and pair selection, the same as T105.
  repro     every suite × 10 tasks × 50 init states, the task's own instruction (run_eval --condition C0, seed 7,
            the suite's default max steps), as T090's 96.40 / 96.85 row for π0.5
  select    T105's pair candidates — phase30 Goal train 90 · compose 35 · Object 50 and the LIBERO-Long candidates
            of phase43 (long_root/pairs.csv, 18) — B's instruction alone in A's scene, init states 0–9; follow =
            B ≥ 8/10 (phase26_pairs.summarize's classes); the paper's main runs then use init 10–19, held-out 20–29
Checkpoints: molmoact2:libero = allenai/MolmoAct2-LIBERO (one checkpoint for all four suites, fp32);
groot:libero = nvidia/GR00T-N1.7-LIBERO/<suite> (one per suite; backbone processor files: Qwen3-VL-2B-Instruct in
place of the gated Cosmos-Reason2-2B, T097). Both through other_models/loaders.py (run_eval, venv_overlay).

Jobs from both models share one pool of GPU slots; a launch waits until the GPU has the model's memory plus a reserve
free (GPU 1: 40 GB kept free for a possible π0.5 training run; others 15 GB), launches on one GPU spaced 90 s apart.
Resumable (a job is done when its episodes.jsonl has all episodes); failed jobs are retried up to 3 times.

  python phase48_models.py run --stages select,paper,repro --models molmoact2,groot --slots 1:2,4:3,5:3,6:2,7:3
  python phase48_models.py summary
Stage paper (phase48_paper.py): the PROTOCOL §5 main runs, SC_PATCH spec per job (other_models/patch_p48.py).
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CIRCUIT = HERE.parent
SHORTCUT = CIRCUIT.parent
REPO = SHORTCUT.parents[1]
for _p in (str(CIRCUIT), str(SHORTCUT), str(SHORTCUT / "sae"), str(CIRCUIT / "phase43")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

OUT = Path("/outputs/VLA-MI/circuit_tracing/phase48_models")
PHASE30 = Path("/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase30")
LONG_ROOT = Path("/outputs/VLA-MI/circuit_tracing/phase43_paper/long_root")
PY_OVERLAY = "/data0/woosung/vla_models/venv_overlay/bin/python"
MODELS = {  # checkpoint, n_action_steps (T096 / T097), GPU memory of one run_eval (MiB, measured on first launch)
    "molmoact2": dict(ckpt="molmoact2:libero", steps="10", mem=27000),
    "groot": dict(ckpt="groot:libero", steps="16", mem=14000),
}
SUITES = ("libero_goal", "libero_object", "libero_spatial", "libero_10")  # Spatial · Long GR00T weights downloaded last
RESERVE = {1: 40000}  # MiB kept free per GPU (default 15000)
LAUNCH_HOLD, MAX_TRIES = 90, 3


def candidates() -> list[dict]:
    import pandas as pd

    p30 = pd.read_csv(PHASE30 / "pairs.csv")
    p30 = p30[p30.set.isin(["train", "compose", "object"])]
    out = [dict(id=r["id"], suite=r["suite"], set=r["set"], root=str(PHASE30)) for r in p30.to_dict("records")]
    lg = pd.read_csv(LONG_ROOT / "pairs.csv")
    out += [dict(id=r["id"], suite=r["suite"], set=r["set"], root=str(LONG_ROOT)) for r in lg.to_dict("records")]
    return out


def n_lines(p: Path) -> int:
    return len(p.read_text().splitlines()) if p.exists() else 0


def train_order() -> list[str]:
    """PROTOCOL §2: the 90 Goal train candidates in one fixed random order (both models); the paper uses, per A task,
    the first 3 follow pairs in this order."""
    import random

    ids = sorted(c["id"] for c in candidates() if c["set"] == "train")
    random.Random(110).shuffle(ids)
    return ids


def n_b(jd: Path) -> tuple[int, int]:
    """(episodes, B successes) of a selection job."""
    ep = jd / "episodes.jsonl"
    if not ep.exists():
        return 0, 0
    es = [json.loads(x) for x in ep.read_text().splitlines()]
    return len(es), sum(bool(e.get("success_new")) for e in es)


def train_done(model: str, cid: str, order: list[str]) -> bool:
    """True when the candidate's A task already has 3 follow pairs among complete candidates earlier in the order (the
    candidate cannot be among the first 3 follow pairs of its task, so it is deferred to the end)."""
    a = cid.split("b")[0]
    k = order.index(cid)
    follow = 0
    for e in order[:k]:
        if e.split("b")[0] != a:
            continue
        n, b = n_b(OUT / model / "select" / e)
        follow += int(n >= 10 and b >= 8)
    return follow >= 3


def jobs_for(model: str, stages: list[str]) -> list[dict]:
    m = MODELS[model]
    jobs = []
    if "select" in stages:
        order = train_order()
        cands = candidates()
        rank = {cid: i for i, cid in enumerate(order)}
        cands = sorted(cands, key=lambda c: (c["set"] != "train", rank.get(c["id"], 0)))  # train first, in order
        for c in cands:
            jd = OUT / model / "select" / c["id"]
            cmd = ["--suite", c["suite"], "--condition", "custom", "--variants-dir", str(Path(c["root"]) / "variants"),
                   "--variants", c["id"], "--episodes", "10", "--init-start", "0", "--video", "first:1"]
            jobs.append(dict(model=model, name=f"select {c['id']}", jd=jd, args=cmd, n_ep=10,
                             train=c["set"] == "train", cid=c["id"]))
    if "repro" in stages:
        for s in SUITES:
            for t in range(10):
                jd = OUT / model / "repro" / s / f"task{t}"
                cmd = ["--suite", s, "--condition", "C0", "--instr-set", str(SHORTCUT / "instructions" / f"{s}.json"),
                       "--tasks", str(t), "--episodes", "50", "--init-start", "0", "--video", "first:1"]
                jobs.append(dict(model=model, name=f"repro {s} t{t}", jd=jd, args=cmd, n_ep=50))
    for j in jobs:
        j["mem"] = m["mem"]
        j["args"] = ["--policy", "pi05", *j["args"], "--checkpoint", m["ckpt"], "--n-action-steps", m["steps"],
                     "--out", str(j["jd"])]
    return jobs


def gpu_free_mib(gpu: int) -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", str(gpu)],
                         capture_output=True, text=True).stdout.strip()
    return int(out) if out.isdigit() else 0


def parse_slots(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        g, n = part.split(":")
        out += [int(g)] * int(n)
    return out


def run(a: argparse.Namespace) -> None:
    """One pool of GPU slots for every stage. Priority: select (Goal train candidates past their task's first 3
    follow pairs are deferred to the very end), then paper (PROTOCOL §5 main runs of the pairs selected so far and,
    once ℓs is fixed, the E3r held-out runs; a feeder looks every 10 min, reloading phase48_paper), then repro, then
    the deferred select jobs. Models interleaved within a stage."""
    stages = a.stages.split(",")
    models = a.models.split(",")
    rank = {"select": 0, "paper": 1, "repro": 2}
    pq: queue.PriorityQueue = queue.PriorityQueue()
    seq = [0]
    known: set[str] = set()
    running: set[str] = set()
    lock = threading.Lock()

    def put(job: dict, prio: int) -> None:
        with lock:
            seq[0] += 1
            pq.put((prio, seq[0], str(job["jd"]), job))

    def is_done(job: dict) -> bool:
        return n_lines(job["jd"] / "episodes.jsonl") >= job["n_ep"]

    def add(jobs_by_model: dict[str, list[dict]], prio: int) -> int:
        n = 0
        for k in range(max([len(v) for v in jobs_by_model.values()] + [0])):
            for m in models:
                lst = jobs_by_model.get(m, [])
                if k < len(lst):
                    j = lst[k]
                    key = str(j["jd"])
                    if key in known or is_done(j):
                        continue
                    known.add(key)
                    put(j, prio)
                    n += 1
        return n

    for st in ("select", "repro"):
        if st in stages:
            print(f"{st}: {add({m: jobs_for(m, [st]) for m in models}, rank[st])} jobs", flush=True)
    feed_state = {"last": 0.0, "new": 0}

    def feed() -> int:
        if "paper" not in stages:
            return 0
        import importlib

        import phase48_paper

        phase48_paper = importlib.reload(phase48_paper)  # code changes (e.g. new conditions) without a restart
        n = add({m: phase48_paper.paper_jobs(m) for m in models}, rank["paper"])
        n += add({m: phase48_paper.ho_jobs(m) for m in models}, rank["paper"])  # E3r held-out once ℓs is fixed
        feed_state["last"], feed_state["new"] = time.time(), n
        if n:
            print(f"[feed] {n} paper jobs ({time.strftime('%m-%d %H:%M')})", flush=True)
        return n

    feed()
    slots = parse_slots(a.slots)
    print(f"{pq.qsize()} jobs on slots {slots} ({time.strftime('%m-%d %H:%M')})", flush=True)
    order = train_order()
    git = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    base = dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4", CUDA_DEVICE_ORDER="PCI_BUS_ID",
                MUJOCO_GL="egl", PYTHONPATH=str(REPO / "src"), TMPDIR="/data3/woosung/tmp",
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    base.pop("SC_PATCH", None)
    base.pop("SC_PATCH_LOG", None)
    launch = {g: threading.Lock() for g in set(slots)}
    feed_lock = threading.Lock()
    fails: list[str] = []
    n_ok = [0]

    def next_job() -> dict | None:
        while True:
            with feed_lock:
                if time.time() - feed_state["last"] > 600:
                    feed()
            try:
                _, _, _, job = pq.get(timeout=30)
                return job
            except queue.Empty:
                with lock:
                    idle = not running
                if idle:
                    with feed_lock:
                        if feed() == 0 and pq.empty():
                            return None

    def worker(gpu: int) -> None:
        while True:
            job = next_job()
            if job is None:
                return
            if is_done(job):
                continue
            if (job.get("train") and not job.get("deferred")
                    and train_done(job["model"], job["cid"], order)):
                job["deferred"] = True
                print(f"[defer] {job['model']} {job['name']} (3 follow pairs of its task earlier in the order)",
                      flush=True)
                put(job, 9)
                continue
            jd = job["jd"]
            jd.mkdir(parents=True, exist_ok=True)
            env = dict(base, CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_EGL_DEVICE_ID=str(gpu))
            if job.get("spec") is not None:
                (jd / "spec.json").write_text(json.dumps(job["spec"], indent=1))
                env |= {"SC_PATCH": str(jd / "spec.json"), "SC_PATCH_LOG": str(jd / "patch_log.json")}
            (jd / "job.json").write_text(json.dumps(dict(model=job["model"], name=job["name"], args=job["args"],
                                                         gpu=gpu, git=git, spec=job.get("spec")), indent=1))
            cmd = [PY_OVERLAY, str(SHORTCUT / "run_eval.py"), *job["args"]]
            need = job["mem"] + RESERVE.get(gpu, 15000)
            t0 = time.time()
            with lock:
                running.add(str(jd))
            try:
                with open(jd / "run.log", "a") as f:
                    with launch[gpu]:
                        while (free := gpu_free_mib(gpu)) < need:
                            print(f"[wait-mem] gpu{gpu} free {free} < {need} ({job['model']} {job['name']})",
                                  flush=True)
                            time.sleep(60)
                        proc = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
                        try:
                            proc.wait(timeout=LAUNCH_HOLD)
                        except subprocess.TimeoutExpired:
                            pass
                    rc = proc.wait()
            finally:
                with lock:
                    running.discard(str(jd))
            ok = rc == 0 and is_done(job)
            tries = job.get("tries", 0) + 1
            if not ok and tries < MAX_TRIES:
                print(f"[retry {tries}] {job['model']} {job['name']} gpu{gpu} rc={rc} {time.time() - t0:.0f}s",
                      flush=True)
                time.sleep(60)
                job["tries"] = tries
                put(job, rank.get(job["name"].split()[0], 1))
                continue
            with lock:
                if not ok:
                    fails.append(f"{job['model']} {job['name']} rc={rc}")
                else:
                    n_ok[0] += 1
                print(f"[{'ok' if ok else f'FAIL rc={rc}'}] {job['model']} {job['name']} gpu{gpu} "
                      f"{time.time() - t0:.0f}s {time.strftime('%m-%d %H:%M:%S')} left~{pq.qsize()}", flush=True)

    ts = [threading.Thread(target=worker, args=(g,), daemon=True) for g in slots]
    for i, t in enumerate(ts):
        t.start()
        time.sleep(15 if i < len(ts) - 1 else 0)
    for t in ts:
        t.join()
    print(f"done: {n_ok[0]} ok, {len(fails)} failed {fails[:20]} ({time.strftime('%m-%d %H:%M')})", flush=True)


def summary(a: argparse.Namespace) -> None:
    import pandas as pd

    from phase26_pairs import outcome

    for model in MODELS:
        md = OUT / model
        # reproduction
        rows = []
        for s in SUITES:
            for t in range(10):
                for e in map(json.loads, (md / "repro" / s / f"task{t}" / "episodes.jsonl").read_text().splitlines()
                             if (md / "repro" / s / f"task{t}" / "episodes.jsonl").exists() else []):
                    rows.append(dict(suite=s, task=t, init=e["init_idx"], success=bool(e.get("success_orig"))))
        if rows:
            r = pd.DataFrame(rows)
            tab = r.groupby("suite").success.agg(["mean", "size"])
            print(f"== {model} reproduction\n{tab.to_string()}")
            r.to_csv(md / "repro_episodes.csv", index=False)
        # selection
        cand = {c["id"]: c for c in candidates()}
        recs = []
        for cid, c in cand.items():
            ep = md / "select" / cid / "episodes.jsonl"
            if not ep.exists():
                continue
            pr = pd.read_csv(Path(c["root"]) / "pairs.csv").set_index("id").loc[cid]
            for e in map(json.loads, ep.read_text().splitlines()):
                recs.append(dict(id=cid, suite=c["suite"], set=c["set"], init=e["init_idx"],
                                 cls=outcome(e, dict(a=pr["a"])), grasp=e.get("first_grasp_object")))
        if not recs:
            continue
        ep = pd.DataFrame(recs)
        ep.to_csv(md / "select_episodes.csv", index=False)
        t = ep.groupby("id").cls.value_counts().unstack(fill_value=0)
        for c in ("B", "A", "other", "none"):
            if c not in t:
                t[c] = 0
        t["n"] = t[["B", "A", "other", "none"]].sum(axis=1)
        t["set"] = [cand[i]["set"] for i in t.index]
        t["suite"] = [cand[i]["suite"] for i in t.index]
        t["pair_class"] = ["follow" if r.B >= 0.8 * r.n else "shortcut" if r.A >= 0.8 * r.n else
                           "partial" if r.B > 0 else "fail" for r in t.itertuples()]
        t.to_csv(md / "select_pairs.csv")
        print(f"== {model} selection (complete pairs: {(t.n >= 10).sum()} / {len(cand)})")
        print(t[t.n >= 10].groupby("set").pair_class.value_counts().unstack(fill_value=0).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--stages", default="select,paper,repro")
    p.add_argument("--models", default="molmoact2,groot")
    p.add_argument("--slots", required=True)
    sub.add_parser("summary")
    a = ap.parse_args()
    {"run": run, "summary": summary}[a.cmd](a)


if __name__ == "__main__":
    main()
