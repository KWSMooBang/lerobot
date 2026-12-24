"""Reach and success per run × block, as PSG (arXiv 2611.32206, evaluation/reach.py reach-2) defines Reach, from the
libero_pro worker's records (first_close_object / first_close_body / first_contact_objects / first_contact_bodies).

  first_close   : the first step whose gripper command goes from <= 0 to > 0 is "on" the object owning the geom
                  nearest the gripper site (worker: ContactProbe.nearest); hit = that object is the target.
  first_contact : the first object / fixture the gripper touches is the target's entity; for a part target
                  (`wooden_cabinet_1:middle`) also the first part body touched (…_top / _middle / _bottom; frame
                  contacts skipped, as PSG) must be that part. Records without `first_part_body` (before this
                  field) fall back to the first contact's bodies (conservative).

  python reach.py [--root /outputs/.../kvmask/guide/pro] [--base base] [--csv out.csv] [--starts 5-49]
Paired gain / loss vs --base on the same (block, task, start state), exact McNemar p, for Succ and Reach.
"""

from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path
from typing import Any


def reached(r: dict[str, Any]) -> bool | None:
    rule, tgt = r.get("reach_rule"), r.get("reach_target")
    if not rule or not tgt:
        return None
    hits = []
    for t in tgt:
        ent, _, part = t.partition(":")
        if rule == "first_close":
            obj, body = r.get("first_close_object"), r.get("first_close_body") or ""
            hits.append(obj == ent and (not part or part in body.lower()))
        else:  # first_contact
            objs = r.get("first_contact_objects") or ([r["first_contact_object"]] if r.get("first_contact_object") else [])
            objs = [o for o in objs if "table" not in o and "floor" not in o]
            if "first_part_body" in r:  # PSG reach-2: the first part body of the entity touched (frame contacts skipped)
                fp = r["first_part_body"] or ""
                part_ok = not part or (fp.startswith(ent) and fp.rsplit("_", 1)[-1] == part)
            else:  # older records: the first contact's bodies only (conservative)
                bodies = [b for b in (r.get("first_contact_bodies") or []) if b.startswith(ent)]
                part_ok = not part or any(part in b.lower() for b in bodies)
            hits.append(bool(objs) and objs[0] == ent and part_ok)
    return any(hits)


def mcnemar(b: int, c: int) -> float:
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def load(run: Path) -> dict[tuple, dict[str, Any]]:
    out = {}
    for f in run.glob("jobs/psg-*/episodes.jsonl"):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            tc = r.get("training_condition_met")  # LIBERO-CF: the training-time behaviour happened instead
            out[(r["block"], r["task_id"], r["init_idx"])] = {"succ": bool(r["success"]), "reach": reached(r),
                                                              "train": None if tc is None else bool(tc)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/outputs/VLA-activation-masking-train/kvmask/guide/pro")
    ap.add_argument("--prefix", default="psg-,psg2-,psg3-,psgcf-,psgcf2-,psgpl-",
                    help="run-id prefixes of the protocol runs (psg-<c>: LIBERO/PRO, psgcf-<c>: LIBERO-CF, psgpl-<c>: LIBERO-Plus Layout; psg2-<c> / psg3-<c> / psgcf2-<c>: re-runs and split-off blocks, which replace the earlier prefix's blocks); same <c> merged")
    ap.add_argument("--base", default="base")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--starts", default=None,
                    help="only these start states, e.g. 5-49 (held-out from a PoC selected on init 0-4); blocks without any are dropped")
    a = ap.parse_args()
    keep = None
    if a.starts:
        keep = set()
        for part in a.starts.split(","):
            lo, _, hi = part.partition("-")
            keep.update(range(int(lo), int(hi or lo) + 1))
    runs: dict[str, dict] = {}
    for pre in a.prefix.split(","):  # a later prefix's run replaces whole blocks of an earlier one (psg2-: re-runs)
        for p in sorted((Path(a.root) / "runs").glob(f"{pre}*")):
            new = {k: v for k, v in load(p).items() if keep is None or k[2] in keep}
            cur = runs.setdefault(p.name[len(pre):], {})
            blocks = {k[0] for k in new}
            for k in [k for k in cur if k[0] in blocks]:
                del cur[k]
            cur.update(new)
    base = runs.get(a.base, {})
    rows = []
    for name, ep in runs.items():
        for blk in sorted({k[0] for k in ep}):
            ks = [k for k in ep if k[0] == blk]
            row: dict[str, Any] = {"run": name, "block": blk, "n": len(ks)}
            for m in ("succ", "reach", "train"):
                vals = [ep[k][m] for k in ks if ep[k][m] is not None]
                row[m] = sum(vals) / len(vals) if vals else None
                pk = [k for k in ks if k in base and ep[k][m] is not None and base[k][m] is not None]
                if name != a.base and pk:
                    lose = sum(base[k][m] and not ep[k][m] for k in pk)
                    gain = sum(ep[k][m] and not base[k][m] for k in pk)
                    row[f"{m}_gain"], row[f"{m}_loss"], row[f"{m}_p"] = gain, lose, mcnemar(lose, gain)
            rows.append(row)
    for r in rows:
        f = lambda x: "  -  " if x is None else f"{100 * x:5.1f}"  # noqa: E731
        tr = "" if r.get("train") is None else f"  train {f(r['train'])}"
        extra = tr + "".join(f"  {m} +{r[f'{m}_gain']}/-{r[f'{m}_loss']} p={r[f'{m}_p']:.3f}"
                        for m in ("succ", "reach") if f"{m}_gain" in r)  # fmt: skip
        print(f"{r['run']:12s} {r['block']:6s} n={r['n']:4d}  succ {f(r['succ'])}  reach {f(r['reach'])}{extra}")
    if a.csv and rows:
        import csv

        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        with open(a.csv, "w") as fh:
            w = csv.DictWriter(fh, keys)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
