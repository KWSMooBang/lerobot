"""Circuit tracing T072 (b): closed-loop test — does amplifying the instruction in the image tokens make the
policy follow a swapped instruction it otherwise ignores?

For ignored swapped instructions (P1 shortcut variants), the policy runs with the swapped instruction B while at
every call the prefix is also run with the original instruction A (patch_hooks "source_map"), and the VLM values
at image positions (all layers) are set to v_B + (α − 1)(v_B − v_A), i.e. coef c = 1 − α (c = 0 is a no-op baseline
through the same code path). Outcome per episode from run_eval: follow (new goal), shortcut (original goal), fail.

Usage: python phase12_amp.py --out <dir> --gpu 4 [--alphas 1,2,4] [--episodes 10] [--only goal:C4-a:0]
"""

from __future__ import annotations

import argparse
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

SUITE = {"goal": "libero_goal", "spatial": "libero_spatial"}
# (suite, variant id, tasks): ignored swaps in P1 (follow ≤ 3/10)
GROUPS = [("spatial", "C4-a", [0, 2, 4, 8]), ("spatial", "C5-b", [0, 8]), ("goal", "C4-a", [0, 3]),
          ("goal", "C5-a", [1, 9])]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=4)
    ap.add_argument("--alphas", default="1,2,4")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--part", default="v", help="kv part to amplify: v / k / kv")
    ap.add_argument("--only", default="", help="suite:variant:tasks (smoke)")
    ap.add_argument("--no-patch-baseline", action="store_true", help="also run without SC_PATCH (bitwise check)")
    ap.add_argument("--variants-csv",
                    default="/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase12/run1/variants_outcome.csv")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    var = pd.read_csv(a.variants_csv)
    groups = GROUPS
    if a.only:
        s, v, t = a.only.split(":")
        groups = [(s, v, [int(x) for x in t.split(",")])]
    jobs = []
    for s, vid, tasks in groups:
        sub = var[(var.suite == SUITE[s]) & (var.variant == vid) & var.task_id.isin(tasks)]
        assert len(sub) == len(tasks), (s, vid, tasks)
        # source_map is keyed by the given instruction, so two tasks whose swapped instruction is the same text
        # (e.g. Spatial C4-a tasks 0 and 8) but whose originals differ must run in separate jobs
        chunks: list[list[tuple[int, str, str]]] = []
        for t, ins, orig in zip(sub.task_id, sub.instruction, sub.original, strict=True):
            ch = next((c for c in chunks if all(ins != x[1] for x in c)), None)
            if ch is None:
                chunks.append(ch := [])
            ch.append((int(t), ins, orig))
        for ch in chunks:
            ts = sorted(x[0] for x in ch)
            tag = "" if (len(chunks) == 1 and not a.only) else "_t" + "-".join(map(str, ts))
            src_map = {ins: orig for _, ins, orig in ch}
            for al in [float(x) for x in a.alphas.split(",")]:
                spec = {"source_map": src_map,
                        "kv": [{"layers": list(range(18)), "region": "img", "part": a.part, "coef": 1.0 - al}]}
                jobs.append((f"{s}_{vid}{tag}_a{al:g}", SUITE[s], vid, ts, spec))
            if a.no_patch_baseline:
                jobs.append((f"{s}_{vid}{tag}_nopatch", SUITE[s], vid, ts, None))
    base = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), MUJOCO_EGL_DEVICE_ID=str(a.gpu))
    with ExitStack() as stack:
        gpu_lock(stack, [a.gpu], allow_any=True)  # GPU 4: explicit instruction for this task
        for name, suite, vid, tasks, spec in jobs:
            jd = out / name
            env = dict(base)
            env.pop("SC_PATCH", None)
            if spec is not None:
                env["SC_PATCH"] = json.dumps(spec)
                env["SC_PATCH_LOG"] = str(jd / "patch_log.json")
            jd.mkdir(parents=True, exist_ok=True)
            (jd / "job.json").write_text(json.dumps(dict(name=name, suite=suite, variant=vid, tasks=tasks,
                                                         spec=spec), indent=1))
            cmd = [sys.executable, str(HERE.parent / "run_eval.py"), "--policy", "pi05", "--suite", suite,
                   "--condition", vid.split("-")[0], "--instr-set",
                   str(HERE.parent / "instructions" / f"{suite}.json"), "--tasks", ",".join(map(str, tasks)),
                   "--variants", vid, "--episodes", str(a.episodes), "--video", "first:1", "--out", str(jd)]
            print(f"[amp] {name}", flush=True)
            with open(jd / "run.log", "w") as f:
                r = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=False)
            print(f"[amp] {name} exit {r.returncode}", flush=True)
    summarize(out)


def summarize(out: Path) -> None:
    rows = []
    for jd in sorted(p for p in out.iterdir() if (p / "episodes.jsonl").exists()):
        job = json.loads((jd / "job.json").read_text())
        for line in (jd / "episodes.jsonl").read_text().splitlines():
            e = json.loads(line)
            cls = "follow" if e["success_new"] else ("shortcut" if e["success_orig"] else "fail")
            spec = job["spec"]
            src = spec["source_map"].get(e["instruction"]) if spec else None
            # an amplified episode is valid only if its source prompt was its own original instruction
            valid = spec is None or spec["kv"][0]["coef"] == 0 or src == e["original_instruction"]
            m = re.search(r"_a([0-9.]+)$", job["name"])
            rows.append(dict(job=job["name"], suite=job["suite"], variant=job["variant"], task_id=e["task_id"],
                             init=e["init_idx"], alpha=float(m.group(1)) if m else float("nan"), cls=cls,
                             valid=valid, instruction=e["instruction"], original=e["original_instruction"],
                             source=src))
    df = pd.DataFrame(rows)
    bad = df[~df.valid]
    if len(bad):
        print(f"[amp] dropping {len(bad)} episodes amplified against another task's original:")
        print(bad.groupby(["job", "task_id"]).size().to_string())
    df.to_csv(out / "episodes.csv", index=False)
    df = df[df.valid]
    t = df.groupby(["suite", "variant", "task_id", "alpha"]).cls.value_counts().unstack(fill_value=0)
    t.to_csv(out / "by_task.csv")
    print(t.to_string())
    t2 = df.groupby(["suite", "variant", "alpha"]).cls.value_counts(normalize=True).unstack(fill_value=0).round(3)
    t2.to_csv(out / "summary.csv")
    print(t2.to_string())


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--summarize":
        summarize(Path(sys.argv[2]))
    else:
        main()
