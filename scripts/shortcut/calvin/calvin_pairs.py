"""Task pairs in one CALVIN scene and their closed-loop patch jobs (T088 step 3; T087 counterpart).

Same scene, same noise, only the instruction differs, so the B baseline of a pair (A, B) is the single-instruction
baseline of B in that condition (single/base). A pair is usable when both A and B reach >= --min of their own
trials. Families (by the two tasks):
  fixture   both move a fixture (drawer, slider, LED, lightbulb)            -> different token lengths mostly
  color     same verb and direction, other block (red / blue / pink)       -> one word swapped, same length
  direction same block and verb, left <-> right                             -> one word swapped, same length
  cross     a block task and a fixture task
Patch jobs give A's instruction, run B's instruction as the source prefix and track [B, A]; outcome
B > A > other > none (calvin_single.outcome).

  python calvin_pairs.py pairs --root DIR                  # pairs.csv from single/base
  python calvin_pairs.py jobs --root DIR --item 1 > jobs.jsonl
  python calvin_pairs.py summarize --root DIR --tag item1
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

FIXTURE = {"open_drawer", "close_drawer", "move_slider_left", "move_slider_right", "turn_on_led", "turn_off_led",
           "turn_on_lightbulb", "turn_off_lightbulb"}
BLOCK = re.compile(r"^(rotate|push|lift)_(red|blue|pink)_block_(right|left|table|slider|drawer)$")
ALL = list(range(18))


def family(a: str, b: str) -> str | None:
    fa, fb = a in FIXTURE, b in FIXTURE
    ma, mb = BLOCK.match(a), BLOCK.match(b)
    if fa and fb:
        return "fixture"
    if ma and mb:
        va, ca, da = ma.groups()
        vb, cb, db = mb.groups()
        if va == vb and da == db and ca != cb:
            return "color"
        if va == vb and ca == cb and da != db and va in ("push", "rotate"):
            return "direction"
        return None
    if (ma and fb) or (fa and mb):
        return "cross"
    return None


def pairs(a: argparse.Namespace) -> None:
    import calvin_common as cc
    from common import load_tokenizer

    base = pd.read_csv(Path(a.root) / "single" / "base" / "summary.csv")
    ann = cc.annotations("validation")
    tk = load_tokenizer()
    ok = base[base.A >= a.min]
    rows = []
    for cond, g in ok.groupby("cond"):
        for ta, tb in itertools.permutations(sorted(g.task), 2):
            fam = family(ta, tb)
            if fam is None:
                continue
            la = len(tk.encode(ann[ta][0] + "\n"))
            lb = len(tk.encode(ann[tb][0] + "\n"))
            rows.append({
                "id": f"{cond}__{ta}__{tb}", "cond": cond, "a": ta, "b": tb, "family": fam,
                "a_text": ann[ta][0], "b_text": ann[tb][0], "equal_len": la == lb,
                "base_a": float(g.set_index("task").A[ta]), "base_b": float(g.set_index("task").A[tb]),
            })
    df = pd.DataFrame(rows)
    df.to_csv(Path(a.root) / "pairs.csv", index=False)
    print(df.groupby(["family", "equal_len"]).size().to_string())
    print(f"{len(df)} ordered pairs over {df.cond.nunique()} conditions")


def item_conds(item: str, equal_len: bool) -> dict[str, dict]:
    """condition name -> patch spec without source_map."""
    if item == "1":  # T087 item 1: which region's keys/values carry the instruction (all layers)
        return {
            "kv_text": {"kv": [{"layers": ALL, "region": "text"}]},
            "kv_img": {"kv": [{"layers": ALL, "region": "img"}]},
            "kv_cam1": {"kv": [{"layers": ALL, "region": "cam1"}]},
            "kv_cam2": {"kv": [{"layers": ALL, "region": "cam2"}]},
            "kv_all": {"kv": [{"layers": ALL, "region": "all"}]},
        }
    if item == "2":  # layer windows picked from the open-loop screen (calvin_screen.py): layer 14 carries most
        return {
            "kv_img_L14": {"kv": [{"layers": [14], "region": "img"}]},
            "kv_img_w12-14": {"kv": [{"layers": [12, 13, 14], "region": "img"}]},
            "kv_img_w8-15": {"kv": [{"layers": list(range(8, 16)), "region": "img"}]},
            "kv_img_drop14": {"kv": [{"layers": [x for x in ALL if x != 14], "region": "img"}]},
            "kv_cam2_w12-14": {"kv": [{"layers": [12, 13, 14], "region": "cam2"}]},
        }
    raise SystemExit(f"unknown item {item}")


def jobs(a: argparse.Namespace) -> None:
    df = pd.read_csv(Path(a.root) / "pairs.csv")
    if a.families:
        df = df[df.family.isin(a.families.split(","))]
    if a.pairs:
        df = df[df.id.isin(a.pairs.split(","))]
    for _, p in df.iterrows():
        for name, spec in item_conds(a.item, bool(p.equal_len)).items():
            if a.conds and name not in a.conds.split(","):
                continue
            patch = {"source_map": {p.a_text: p.b_text}, **spec}
            print(json.dumps({"id": f"{p.id}__{name}", "pair": p.id, "patch_cond": name, "cond": p.cond,
                              "task": p.a, "b_task": p.b, "text": p.a_text, "track": [p.b, p.a],
                              "patch": patch}))


def summarize(a: argparse.Namespace) -> None:
    """Per pair × patch condition outcome rates (single/<tag>) and the family × condition table."""
    from calvin_single import outcome

    root = Path(a.root)
    pairs_df = pd.read_csv(root / "pairs.csv").set_index("id")
    out = root / "single" / a.tag
    recs = []
    for jf in sorted(out.glob("*.job.json")):
        job = json.loads(jf.read_text())
        rows = [json.loads(x) for x in (out / f"{job['id']}.jsonl").open()]
        oc = [outcome(r, job["task"], job["b_task"]) for r in rows]
        n = len(oc)
        p = pairs_df.loc[job["pair"]]
        recs.append({"pair": job["pair"], "cond": job["patch_cond"], "family": p.family, "equal_len": p.equal_len,
                     "n": n, **{k: oc.count(k) / n for k in ("B", "A", "other", "none")}})
    df = pd.DataFrame(recs)
    df.to_csv(out / "by_pair_cond.csv", index=False)
    df["follow"] = df.B >= 0.8
    tab = df.groupby(["family", "cond"])[["B", "A", "other", "none", "follow"]].mean().round(2)
    tab["pairs"] = df.groupby(["family", "cond"]).size()
    print(tab.to_string())
    allf = df.groupby("cond")[["B", "A", "other", "none", "follow"]].mean().round(2)
    allf["pairs"] = df.groupby("cond").size()
    print(allf.to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pairs")
    p.add_argument("--root", required=True)
    p.add_argument("--min", type=float, default=0.8)
    j = sub.add_parser("jobs")
    j.add_argument("--root", required=True)
    j.add_argument("--item", default="1")
    j.add_argument("--families", default="")
    j.add_argument("--pairs", default="")
    j.add_argument("--conds", default="")
    s = sub.add_parser("summarize")
    s.add_argument("--root", required=True)
    s.add_argument("--tag", default="item1")
    a = ap.parse_args()
    {"pairs": pairs, "jobs": jobs, "summarize": summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
