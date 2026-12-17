"""Same-scene instruction pairs in VLABench (T089 step 2) and their patching jobs.

  base-jobs : one job per (task, episode, candidate object): the episode's scene with the instruction naming that
              candidate (the configured target's surface swapped for the candidate's, exactly one occurrence).
  pairs     : from single/<tag>/summary.csv, ordered pairs (A, B) of one scene whose single-instruction target
              rates are both >= --min; pairs.csv
  jobs      : patching jobs for an item (source_map {clean A text: clean B text} + kv/resid spec), run with
              vlabench_single.py run --jobs
  summarize : B / A / other / none per pair × patch condition

The policy sees the cleaned prompt (openpi: "_" -> " "), which is also what patch_hooks matches source_map keys
against, so source_map uses cleaned texts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vlabench_common as vc  # noqa: E402

N_LAYERS = 18


def clean(text: str) -> str:
    return text.strip().replace("_", " ").replace("\n", " ")


def base_jobs(a: argparse.Namespace) -> None:
    from vlabench_single import parse_eps

    cfgs = vc.track_configs(a.track)
    rows = []
    for task in a.tasks.split(",") if a.tasks else vc.TASKS:
        for ep in parse_eps(a.episodes):
            cfg = cfgs[task][ep]
            cands = vc.candidates(task, cfg)
            target = next(iter(cands))
            text = vc.instruction(cfg)
            for c, info in cands.items():
                t = text if c == target else vc.swap_instruction(text, cands[target]["surface"], info["surface"])
                rows.append({"id": f"{task}__e{ep:02d}__{c}", "task": task, "track": a.track, "ep": ep, "a": c,
                             "b": None, "target": c, "text": t, "patch": None, "configured": c == target})
    rows.sort(key=lambda r: not r["configured"])  # the official episodes (= track benchmark) first
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} jobs -> {a.out}")


def stage2(a: argparse.Namespace) -> None:
    """jobs of the (scene, candidate) runs that hit their target in every trial so far, in scenes with at least
    --min-cands such runs; rerun with --trials N to extend them (finished trials are kept)."""
    import pandas as pd

    root = Path(a.root)
    df = pd.read_csv(root / "single" / a.tag / "summary.csv")
    ok = df[df["target_rate"] >= 1.0]
    keep = ok.groupby(["task", "ep"])["id"].transform("size") >= a.min_cands
    ids = set(ok[keep]["id"])
    rows = [json.loads(x) for x in Path(a.jobs).read_text().splitlines() if x]
    rows = [r for r in rows if r["id"] in ids]
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    sc = ok[keep].groupby("task")["ep"].nunique()
    print(f"{len(rows)} runs in {ok[keep].groupby(['task', 'ep']).ngroups} scenes -> {a.out}\n{sc.to_string()}")


def pairs(a: argparse.Namespace) -> None:
    import pandas as pd
    from vlabench_policy import prompt_ids

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common import load_tokenizer

    tk = load_tokenizer()
    root = Path(a.root)
    df = pd.read_csv(root / "single" / a.tag / "summary.csv")
    jobs = {json.loads(p.read_text())["id"]: json.loads(p.read_text()) for p in (root / "single" / a.tag).glob("*.job.json")}
    df["text"] = df["id"].map(lambda i: jobs[i]["text"])
    ok = df[(df["target_rate"] >= a.min) & (df["n"] >= a.min_n)]
    recs = []
    for (task, ep), g in ok.groupby(["task", "ep"]):
        g = g.set_index("target")
        for ta in g.index:
            for tb in g.index:
                if ta == tb:
                    continue
                la = int(prompt_ids(tk, g.loc[ta, "text"])[1].sum())
                lb = int(prompt_ids(tk, g.loc[tb, "text"])[1].sum())
                recs.append({"pair": f"{task}__e{ep:02d}__{ta}__{tb}", "task": task, "ep": int(ep), "a": ta, "b": tb,
                             "a_text": g.loc[ta, "text"], "b_text": g.loc[tb, "text"],
                             "rate_a": g.loc[ta, "target_rate"], "rate_b": g.loc[tb, "target_rate"],
                             "len_a": la, "len_b": lb, "equal_len": la == lb})
    out = pd.DataFrame(recs)
    out.to_csv(root / "pairs.csv", index=False)
    print(f"{len(out)} ordered pairs from {ok.groupby(['task', 'ep']).ngroups} scenes "
          f"({len(ok)} of {len(df)} (scene, target) at >= {a.min})")
    if len(out):
        print(out.groupby("task").agg(pairs=("pair", "size"), scenes=("ep", "nunique"),
                                      equal_len=("equal_len", "mean")).to_string())


def item_conds(item: str) -> dict[str, list[dict[str, Any]]]:
    allL = list(range(N_LAYERS))
    if item == "1":  # which region's keys/values carry the instruction to the action expert (all layers)
        return {f"kv_{r}": [{"layers": allL, "region": r}] for r in ("text", "img", "cam1", "cam2", "cam3", "all")}
    if item == "1n":  # necessity: everything from B except one camera
        return {
            "kv_all_but_cam1": [{"layers": allL, "region": r} for r in ("text", "cam2", "cam3")],
            "kv_all_but_cam2": [{"layers": allL, "region": r} for r in ("text", "cam1", "cam3")],
            "kv_all_but_cam3": [{"layers": allL, "region": r} for r in ("text", "cam1", "cam2")],
            "kv_cam12": [{"layers": allL, "region": r} for r in ("cam1", "cam2")],
            "kv_cam13": [{"layers": allL, "region": r} for r in ("cam1", "cam3")],
            "kv_cam23": [{"layers": allL, "region": r} for r in ("cam2", "cam3")],
        }
    if item == "2":  # which VLM layers of the image KV (CALVIN T088 item 2 windows)
        return {
            "kv_img_L14": [{"layers": [14], "region": "img"}],
            "kv_img_w12-14": [{"layers": [12, 13, 14], "region": "img"}],
            "kv_img_w8-15": [{"layers": list(range(8, 16)), "region": "img"}],
            "kv_img_drop14": [{"layers": [x for x in allL if x != 14], "region": "img"}],
        }
    raise ValueError(item)


def jobs(a: argparse.Namespace) -> None:
    import pandas as pd

    root = Path(a.root)
    pr = pd.read_csv(root / "pairs.csv")
    if a.pairs:
        pr = pr[pr["pair"].isin(a.pairs.split(","))]
    if a.max_per_task:
        pr = pr.groupby("task", group_keys=False).apply(
            lambda g: g.sample(min(len(g), a.max_per_task), random_state=0))
    conds = item_conds(a.item)
    rows = []
    for _, p in pr.iterrows():
        for cname, kv in conds.items():
            rows.append({"id": f"{p['pair']}__{cname}", "pair": p["pair"], "patch_cond": cname, "task": p["task"],
                         "track": a.track, "ep": int(p["ep"]), "a": p["a"], "b": p["b"], "target": p["a"],
                         "text": p["a_text"],
                         "patch": {"source_map": {clean(p["a_text"]): clean(p["b_text"])}, "kv": kv}})
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} jobs ({pr['pair'].nunique()} pairs x {len(conds)} conds) -> {a.out}")


def summarize(a: argparse.Namespace) -> None:
    import pandas as pd
    from vlabench_single import outcome

    out = Path(a.root) / "single" / a.tag
    recs = []
    for jf in sorted(out.glob("*.job.json")):
        job = json.loads(jf.read_text())
        rows = [json.loads(x) for x in (out / f"{job['id']}.jsonl").open()]
        rows = [r for r in rows if not r.get("error")]
        if not rows:
            continue
        oc = [outcome(r, job["a"], job["b"]) for r in rows]
        recs.append({"pair": job["pair"], "task": job["task"], "cond": job["patch_cond"], "n": len(rows),
                     **{k: oc.count(k) / len(rows) for k in ("B", "A", "other", "none")}})
    df = pd.DataFrame(recs)
    df.to_csv(out / "by_pair_cond.csv", index=False)
    tab = df.pivot_table(index="task", columns="cond", values="B", aggfunc="mean")
    tab.loc["mean"] = df.pivot_table(index="pair", columns="cond", values="B").mean()
    tab.to_csv(out / "B_task_cond.csv")
    with pd.option_context("display.width", 220):
        print("B rate (mean over pairs)")
        print(tab.round(2).to_string())
        print("\nA rate")
        print(df.pivot_table(index="task", columns="cond", values="A", aggfunc="mean").round(2).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("base-jobs")
    p.add_argument("--out", required=True)
    p.add_argument("--track", default="track_1_in_distribution")
    p.add_argument("--tasks", default="")
    p.add_argument("--episodes", default="0-49")
    p = sub.add_parser("stage2")
    p.add_argument("--root", required=True)
    p.add_argument("--tag", default="base")
    p.add_argument("--jobs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--min-cands", type=int, default=2)
    p = sub.add_parser("pairs")
    p.add_argument("--root", required=True)
    p.add_argument("--tag", default="base")
    p.add_argument("--min", type=float, default=0.8)
    p.add_argument("--min-n", type=int, default=5)
    p = sub.add_parser("jobs")
    p.add_argument("--root", required=True)
    p.add_argument("--item", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--track", default="track_1_in_distribution")
    p.add_argument("--pairs", default="")
    p.add_argument("--max-per-task", type=int, default=0)
    p = sub.add_parser("summarize")
    p.add_argument("--root", required=True)
    p.add_argument("--tag", required=True)
    a = ap.parse_args()
    {"base-jobs": base_jobs, "stage2": stage2, "pairs": pairs, "jobs": jobs, "summarize": summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
