"""Circuit tracing T087 (stage 26), step 1: task pairs for the activation-patching study, and their baselines.

T056 / T058 found the VLM → action-expert path for one LIBERO-Goal pair (bowl → stove / plate). This stage repeats
the analysis over every contrastive pair (A, B) of LIBERO-Goal and LIBERO-Object whose B can be judged in A's scene.
Each pair is a custom variant (run_eval --condition custom): A's scene and init states, B's instruction and goal,
every training goal of the suite tracked. Step 1 runs each variant unpatched (the B instruction in A's scene) to
sort the pairs into followed / partial / shortcut / fail; the patching conditions come later.

Pair sets (ids):
  self     gs<a> / os<a>       A's own instruction in A's scene (the A baseline)
  train    ga<a>b<b>           LIBERO-Goal, every ordered pair of the 10 training tasks (90)
  compose  gc<a>_<gNN>         LIBERO-Goal, A = a training task, B = a T076 composition sentence that changes one
                               phrase of A (object, destination or drawer) (35)
  object   oa<a>b<b>           LIBERO-Object, B = another object that stands in A's scene (training sentence of
                               task b, A's layout) (50)

Usage:
  python phase26_pairs.py specs --out <root>                 write <root>/variants/<suite>/<id>.yaml + pairs.csv
  python phase26_pairs.py run --out <root> --gpu 2 [--sets self,train,object,compose] [--jobs 2] [--episodes 10]
  python phase26_pairs.py summarize --out <root>
Build the variants (CPU) between specs and run:
  python ../variants/cli.py build --suite libero_goal --variants-dir <root>/variants   (and libero_object)
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "sae"))

GOAL_TASKS = ["open the middle drawer of the cabinet", "put the bowl on the stove",
              "put the wine bottle on top of the cabinet", "open the top drawer and put the bowl inside",
              "put the bowl on top of the cabinet", "push the plate to the front of the stove",
              "put the cream cheese in the bowl", "turn on the stove", "put the bowl on the plate",
              "put the wine bottle on the rack"]  # LIBERO-Goal task ids 0–9 (benchmark order)
GOAL_GOALS = [["Open wooden_cabinet_1_middle_region"], ["On akita_black_bowl_1 flat_stove_1_cook_region"],
              ["On wine_bottle_1 wooden_cabinet_1_top_side"], ["In akita_black_bowl_1 wooden_cabinet_1_top_region"],
              ["On akita_black_bowl_1 wooden_cabinet_1_top_side"], ["On plate_1 main_table_stove_front_region"],
              ["On cream_cheese_1 akita_black_bowl_1"], ["Turnon flat_stove_1"], ["On akita_black_bowl_1 plate_1"],
              ["On wine_bottle_1 wine_rack_1_top_region"]]  # = scripts/shortcut/variants/libero_goal/ctl_t0*_train
OBJECTS = ["alphabet_soup", "cream_cheese", "salad_dressing", "bbq_sauce", "ketchup", "tomato_sauce", "butter",
           "milk", "chocolate_pudding", "orange_juice"]  # LIBERO-Object task ids 0–9 (benchmark order)
# objects in each LIBERO-Object scene besides the basket (the task's bddl :objects)
OBJECT_SCENES = {
    "alphabet_soup": "butter cream_cheese milk salad_dressing tomato_sauce",
    "bbq_sauce": "alphabet_soup chocolate_pudding cream_cheese ketchup salad_dressing",
    "butter": "bbq_sauce chocolate_pudding ketchup orange_juice tomato_sauce",
    "chocolate_pudding": "alphabet_soup bbq_sauce ketchup orange_juice salad_dressing",
    "cream_cheese": "alphabet_soup butter milk orange_juice tomato_sauce",
    "ketchup": "alphabet_soup bbq_sauce cream_cheese milk salad_dressing",
    "milk": "butter chocolate_pudding cream_cheese orange_juice tomato_sauce",
    "orange_juice": "bbq_sauce butter chocolate_pudding ketchup salad_dressing",
    "salad_dressing": "alphabet_soup cream_cheese ketchup milk tomato_sauce",
    "tomato_sauce": "bbq_sauce butter chocolate_pudding milk orange_juice",
}
# T076 composition sentences (cand31, /outputs/.../libero_goal_composition/_raw/variants)
COMPOSE = {
    "g01": ("open the bottom drawer of the cabinet", ["Open wooden_cabinet_1_bottom_region"]),
    "g02": ("open the top drawer of the cabinet", ["Open wooden_cabinet_1_top_region"]),
    "g08": ("put the wine bottle on the stove", ["On wine_bottle_1 flat_stove_1_cook_region"]),
    "g09": ("put the bowl on the rack", ["On akita_black_bowl_1 wine_rack_1_top_region"]),
    "g10": ("put the cream cheese on the stove", ["On cream_cheese_1 flat_stove_1_cook_region"]),
    "g11": ("put the bowl in front of the stove", ["On akita_black_bowl_1 main_table_stove_front_region"]),
    "g12": ("put the plate on the stove", ["On plate_1 flat_stove_1_cook_region"]),
    "g14": ("put the wine bottle in the bowl", ["On wine_bottle_1 akita_black_bowl_1"]),
    "g15": ("put the wine bottle on the plate", ["On wine_bottle_1 plate_1"]),
    "g16": ("put the cream cheese on top of the cabinet", ["On cream_cheese_1 wooden_cabinet_1_top_side"]),
    "g17": ("put the wine bottle in front of the stove", ["On wine_bottle_1 main_table_stove_front_region"]),
    "g19": ("put the plate on top of the cabinet", ["On plate_1 wooden_cabinet_1_top_side"]),
    "g20": ("open the top drawer and put the wine bottle inside", ["In wine_bottle_1 wooden_cabinet_1_top_region"]),
    "g21": ("open the top drawer and put the cream cheese inside", ["In cream_cheese_1 wooden_cabinet_1_top_region"]),
    "g22": ("open the bottom drawer and put the bowl inside", ["In akita_black_bowl_1 wooden_cabinet_1_bottom_region"]),
    "g25": ("put the cream cheese in front of the stove", ["On cream_cheese_1 main_table_stove_front_region"]),
    "g26": ("put the cream cheese on the plate", ["On cream_cheese_1 plate_1"]),
    "g27": ("put the cream cheese on the rack", ["On cream_cheese_1 wine_rack_1_top_region"]),
}
# (A training task, composition id, what changes)
COMPOSE_PAIRS = (
    [(6, g, "dest") for g in ("g10", "g16", "g25", "g26", "g27")]  # cream cheese
    + [(a, g, "dest") for a in (9, 2) for g in ("g08", "g14", "g15", "g17")]  # wine bottle
    + [(a, g, "dest") for a in (1, 4, 8) for g in ("g09", "g11")]  # bowl
    + [(1, g, "object") for g in ("g08", "g10", "g12")]  # ... on the stove
    + [(a, g, "object") for a in (4, 2) for g in ("g16", "g19")]  # ... on top of the cabinet
    + [(8, g, "object") for g in ("g15", "g26")]  # ... on the plate
    + [(9, g, "object") for g in ("g09", "g27")]  # ... on the rack
    + [(3, g, "object") for g in ("g20", "g21")]  # open the top drawer and put ... inside
    + [(3, "g22", "dest"), (0, "g01", "dest"), (0, "g02", "dest")]  # drawer
)
GOAL_CHANGE = {frozenset(p): "dest" for p in [(1, 8), (1, 4), (4, 8), (2, 9)]} | {frozenset((2, 4)): "object"}
SETS = ("self", "train", "object", "compose")



def ckpt_args(ckpt: str | None) -> list[str]:
    """run_eval arguments for a checkpoint other than the default pi05lib (T090: openpi's official pi05_libero runs
    its own setting, a 10-step chunk replanned every 5 steps)."""
    if not ckpt:
        return []
    steps = {"openpi": "5", "groot": "16"}.get(ckpt.split(":")[0], "10")  # T096 / T097: molmoact2 10, groot 16
    return ["--checkpoint", ckpt, "--n-action-steps", steps]

def obj_instr(o: str) -> str:
    return f"pick up the {o.replace('_', ' ')} and place it in the basket"


def obj_goal(o: str) -> list[str]:
    return [f"In {o}_1 basket_1_contain_region"]


def pairs() -> list[dict]:
    rows = []
    for a in range(10):
        rows.append(dict(id=f"gs{a}", suite="libero_goal", set="self", a=a, b=str(a), change="self",
                         instr_a=GOAL_TASKS[a], instr_b=GOAL_TASKS[a], goal_b=GOAL_GOALS[a]))
        rows.append(dict(id=f"os{a}", suite="libero_object", set="self", a=a, b=str(a), change="self",
                         instr_a=obj_instr(OBJECTS[a]), instr_b=obj_instr(OBJECTS[a]), goal_b=obj_goal(OBJECTS[a])))
    for a in range(10):
        for b in range(10):
            if a != b:
                rows.append(dict(id=f"ga{a}b{b}", suite="libero_goal", set="train", a=a, b=str(b),
                                 change=GOAL_CHANGE.get(frozenset((a, b)), "other"), instr_a=GOAL_TASKS[a],
                                 instr_b=GOAL_TASKS[b], goal_b=GOAL_GOALS[b]))
    for a, oa in enumerate(OBJECTS):
        for ob in OBJECT_SCENES[oa].split():
            b = OBJECTS.index(ob)
            rows.append(dict(id=f"oa{a}b{b}", suite="libero_object", set="object", a=a, b=str(b), change="object",
                             instr_a=obj_instr(oa), instr_b=obj_instr(ob), goal_b=obj_goal(ob)))
    for a, g, ch in COMPOSE_PAIRS:
        rows.append(dict(id=f"gc{a}_{g}", suite="libero_goal", set="compose", a=a, b=g, change=ch,
                         instr_a=GOAL_TASKS[a], instr_b=COMPOSE[g][0], goal_b=COMPOSE[g][1]))
    return rows


def specs(a: argparse.Namespace) -> None:
    import pandas as pd
    import yaml

    from common import load_tokenizer

    tok = load_tokenizer()
    out = Path(a.out)
    rows = pairs()
    for r in rows:
        d = out / "variants" / r["suite"]
        d.mkdir(parents=True, exist_ok=True)
        spec = dict(suite=r["suite"], base_task=r["a"], id=r["id"], instruction=r["instr_b"], goal=r["goal_b"],
                    init="keep", group=f"T087-{r['set']}", pair=r["id"],
                    notes=f"T087 pair: scene/init of task {r['a']} ({r['instr_a']}), instruction B ({r['change']})")
        (d / f"{r['id']}.yaml").write_text(f"# T087 {r['set']} pair\n" + yaml.safe_dump(spec, sort_keys=False))
        if r["set"] != "self":  # patch target: the policy gets A's instruction, B's goal is the new goal
            spec = dict(spec, id=f"t_{r['id']}", instruction=r["instr_a"], group=f"T087-target-{r['set']}",
                        notes=f"T087 patch target of {r['id']}: instruction A, new goal = B's goal")
            (d / f"t_{r['id']}.yaml").write_text("# T087 patch target\n" + yaml.safe_dump(spec, sort_keys=False))
        ia = tok(r["instr_a"], add_special_tokens=False)["input_ids"]
        ib = tok(r["instr_b"], add_special_tokens=False)["input_ids"]
        r["ntok_a"], r["ntok_b"] = len(ia), len(ib)
        r["equal_len"] = len(ia) == len(ib)
        r["n_diff_tok"] = sum(x != y for x, y in zip(ia, ib)) if len(ia) == len(ib) else None
        r["goal_b"] = " & ".join(r["goal_b"])
    df = pd.DataFrame(rows)
    df.to_csv(out / "pairs.csv", index=False)
    print(df.groupby(["suite", "set"]).agg(n=("id", "size"), equal_len=("equal_len", "sum")).to_string())


def run(a: argparse.Namespace) -> None:
    import pandas as pd

    from collect import gpu_lock

    out = Path(a.out)
    df = pd.read_csv(out / "pairs.csv")
    sets = a.sets.split(",")
    todo = [r for s in sets for r in df[df.set == s].to_dict("records")]
    if a.ids:
        keep = set(a.ids.split(","))
        todo = [r for r in todo if r["id"] in keep]
    base = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), MUJOCO_EGL_DEVICE_ID=str(a.gpu))
    base.setdefault("OMP_NUM_THREADS", "4")  # torch CPU pool defaults to 112 spinning threads per run_eval
    if a.wire:
        base["SC_WIRE"] = "1"

    def one(r: dict) -> None:
        jd = out / "baseline" / r["id"]
        ep = jd / "episodes.jsonl"
        if ep.exists() and len(ep.read_text().splitlines()) >= a.episodes:
            return
        jd.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(HERE.parent / "run_eval.py"), "--policy", "pi05", "--suite", r["suite"],
               "--condition", "custom", "--variants-dir", str(out / "variants"), "--variants", r["id"],
               "--episodes", str(a.episodes), "--video", a.video, "--out", str(jd), *ckpt_args(a.checkpoint)]
        t0 = time.time()
        with open(jd / "run.log", "a") as f:
            rc = subprocess.run(cmd, env=base, stdout=f, stderr=subprocess.STDOUT, check=False).returncode
        tag = "ok" if rc == 0 else f"FAIL rc={rc}"
        print(f"[{tag}] {r['id']} gpu{a.gpu} {time.time() - t0:.0f}s {time.strftime('%H:%M:%S')}", flush=True)

    with ExitStack() as stack:
        gpu_lock(stack, [a.gpu], allow_any=True)  # GPU 2: explicit instruction for this task
        with ThreadPoolExecutor(a.jobs) as pool:
            list(pool.map(one, todo))
    summarize(a)


def outcome(e: dict, r: dict) -> str:
    """B (B's goal reached) > A (A's training goal) > other (another training goal) > none."""
    gr = ast.literal_eval(e["goals_reached"]) if isinstance(e["goals_reached"], str) else e["goals_reached"]
    hit = {int(k[1:]) for k, v in (gr or {}).items() if v is not None and k.startswith("t")}
    if e["success_new"]:
        return "B"
    if e.get("success_orig") or int(r["a"]) in hit:
        return "A"
    return "other" if hit else "none"


def summarize(a: argparse.Namespace) -> None:
    import pandas as pd

    out = Path(a.out)
    df = pd.read_csv(out / "pairs.csv")
    rows = []
    for r in df.to_dict("records"):
        ep = out / "baseline" / r["id"] / "episodes.jsonl"
        if not ep.exists():
            continue
        for line in ep.read_text().splitlines():
            e = json.loads(line)
            rows.append(dict(id=r["id"], suite=r["suite"], set=r["set"], change=r["change"], init=e["init_idx"],
                             cls=outcome(e, r), t_new=e.get("t_new"), grasp=e.get("first_grasp_object")))
    if not rows:
        print("no episodes yet")
        return
    ep = pd.DataFrame(rows)
    ep.to_csv(out / "baseline_episodes.csv", index=False)
    t = ep.groupby("id").cls.value_counts().unstack(fill_value=0)
    for c in ("B", "A", "other", "none"):
        if c not in t:
            t[c] = 0
    t["n"] = t[["B", "A", "other", "none"]].sum(axis=1)
    t["grasp"] = ep.groupby("id").grasp.agg(lambda x: "|".join(f"{k}:{v}" for k, v in x.value_counts().items()))
    t = df.set_index("id")[["suite", "set", "change", "a", "b", "instr_b", "equal_len"]].join(t, how="inner")

    def cls(r: "pd.Series") -> str:
        if r.set == "self":
            return "self"
        if r.B >= 0.8 * r.n:
            return "follow"
        if r.A >= 0.8 * r.n:
            return "shortcut"
        return "partial" if r.B > 0 else "fail"

    t["pair_class"] = t.apply(cls, axis=1)
    t.to_csv(out / "baseline_pairs.csv")
    print(t.groupby(["suite", "set"]).pair_class.value_counts().unstack(fill_value=0).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["specs", "run", "summarize"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--ids", default="", help="comma list: only these variant ids")
    ap.add_argument("--jobs", type=int, default=2, help="run_eval processes at once on the GPU")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--video", default="first:1")
    ap.add_argument("--no-wire", dest="wire", action="store_false", help="do not keep the policy-call observations")
    ap.add_argument("--checkpoint", default=None, help="T090: e.g. openpi:pi05_libero (default: pi05lib)")
    a = ap.parse_args()
    {"specs": specs, "run": run, "summarize": summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
