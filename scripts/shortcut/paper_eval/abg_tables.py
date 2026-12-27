"""B (first-close failure taxonomy) and G (paired significance) for the PSG-protocol runs, read-only.

Source: the per-episode records of the PSG-protocol runs (VLA-activation-masking-train guide/pro/runs/<run>/jobs/psg-*/
episodes.jsonl). Run ids <prefix><method>; a later prefix replaces whole blocks of an earlier one for the same method
(psg2-/psg3- over psg-, psgcf2- over psgcf-), as guide/reach.py merges them. Nothing under that tree is written.

B  first close (the first step whose gripper command goes from <= 0 to > 0; the worker stores the object owning the
   geom nearest the gripper site) classified as
     target   : the object is the entity of the episode's reach target (a part target `wooden_cabinet_1:top` counts by entity)
     fixture  : a fixture of the suite, data-driven from the suite's bddl files (see fixtures())
     other    : any other object of the scene (a movable distractor)
     none     : the gripper never closed
   plus success within each class. Blocks: PRO Position O/G/S, Target Displacement (OS-G) bins, LIBERO-CF S/O/OOD.
G  exact McNemar (two-sided, binomial on the discordant pairs) on success and reach for the paired comparisons, pairing on
   (block, task, start state); per block and pooled per benchmark group; Holm within each metric over the whole table
   (per-block rows, and separately the pooled rows); hierarchical bootstrap 95% CI of the paired difference (resample
   tasks, then start states within each drawn task; pooled rows resample each block independently).

  python abg_tables.py [--starts 0-49|5-49] [--out /outputs/VLA-MI/paper_eval]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from math import comb
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

ROOT = Path("/outputs/VLA-activation-masking-train/kvmask/guide/pro")
PREFIXES = ("psg-", "psg2-", "psg3-", "psgcf-", "psgcf2-", "psgpl-", "psgos-")  # later replaces earlier, per block
METHODS = ("pi0", "base", "cag", "psg", "cflow", "wback", "ko_wall", "kow_vg_g075")
NAMES = {"pi0": "π0", "base": "π0.5", "cag": "CAG", "psg": "PSG", "cflow": "ContrastFlow", "wback": "Write-Back",
         "ko_wall": "ko_wall", "kow_vg_g075": "kow_vg_g075"}  # fmt: skip
ORIG_BDDL = Path("/data3/woosung/envs/libero_pro/libero_pro_src/libero/libero/bddl_files")
B_BLOCKS = ("PP-O", "PP-G", "PP-S", "OS-G", "CF-S", "CF-O", "CF-OOD")
OS_BINS = (("<20 cm", 0.0, 0.20), ("20–30 cm", 0.20, 0.30), (">30 cm", 0.30, 9.9))
CLASSES = ("target", "other", "fixture", "none")
COMPARE = (("kow_vg_g075", "base"), ("kow_vg_g075", "psg"), ("ko_wall", "base"))
GROUPS = {  # pooled rows of G
    "LIBERO": ("L-S", "L-O", "L-G", "L-L"),
    "PRO Position": ("PP-O", "PP-G", "PP-S"),
    "PRO Task": ("PT-O", "PT-G", "PT-S"),
    "LIBERO-Plus": ("PL",),
    "LIBERO-CF": ("CF-S", "CF-O", "CF-OOD"),
    "Target Displacement": ("OS-G",),
    "PRO+Plus+CF+OS (perturbed)": ("PP-O", "PP-G", "PP-S", "PT-O", "PT-G", "PT-S", "PL", "CF-S", "CF-O", "CF-OOD", "OS-G"),
}
BLOCK_ORDER = ("L-S", "L-O", "L-G", "L-L", "PP-O", "PP-G", "PP-S", "PT-O", "PT-G", "PT-S", "PL", "CF-S", "CF-O", "CF-OOD",
               "OS-G")  # fmt: skip
N_BOOT, BOOT_SEED = 10_000, 27


# ---------------------------------------------------------------- records
def reached(r: dict[str, Any]) -> bool | None:
    """PSG reach-2, copied from VLA-activation-masking-train scripts/shortcut/kvmask/guide/reach.py (lab/vla-train)."""
    rule, tgt = r.get("reach_rule"), r.get("reach_target")
    if not rule or not tgt:
        return None
    hits = []
    for t in tgt:
        ent, _, part = t.partition(":")
        if rule == "first_close":
            obj, body = r.get("first_close_object"), r.get("first_close_body") or ""
            hits.append(obj == ent and (not part or part in body.lower()))
        else:
            objs = r.get("first_contact_objects") or ([r["first_contact_object"]] if r.get("first_contact_object") else [])
            objs = [o for o in objs if "table" not in o and "floor" not in o]
            if "first_part_body" in r:
                fp = r["first_part_body"] or ""
                part_ok = not part or (fp.startswith(ent) and fp.rsplit("_", 1)[-1] == part)
            else:
                bodies = [b for b in (r.get("first_contact_bodies") or []) if b.startswith(ent)]
                part_ok = not part or any(part in b.lower() for b in bodies)
            hits.append(bool(objs) and objs[0] == ent and part_ok)
    return any(hits)


def load_runs(root: Path, starts: set[int] | None) -> dict[str, dict[tuple, dict]]:
    """method -> {(block, task, start): record}, merged as guide/reach.py does (a later prefix replaces whole blocks)."""
    runs: dict[str, dict[tuple, dict]] = {}
    for pre in PREFIXES:
        for p in sorted((root / "runs").glob(f"{pre}*")):
            m = p.name[len(pre):]
            if m not in METHODS:
                continue
            new: dict[tuple, dict] = {}
            for f in p.glob("jobs/psg-*/episodes.jsonl"):
                for line in f.read_text().splitlines():
                    r = json.loads(line)
                    if starts is not None and r["init_idx"] not in starts:
                        continue
                    k = (r["block"], r["task_id"], r["init_idx"])
                    assert k not in new, (p, k)
                    new[k] = r
            cur = runs.setdefault(m, {})
            blocks = {k[0] for k in new}
            for k in [k for k in cur if k[0] in blocks]:
                del cur[k]
            cur.update(new)
    return runs


# ---------------------------------------------------------------- fixtures (data-driven)
def parse_bddl(path: Path) -> tuple[set[str], set[str], list[tuple[str, list[str]]]]:
    txt = path.read_text()

    def section(name: str) -> set[str]:
        m = re.search(rf"\(:{name}\s*(.*?)\n\s*\)", txt, re.S)
        lines = m.group(1).splitlines() if m else []
        return {n for ln in lines if " - " in ln for n in ln.split(" - ")[0].split()}  # `bowl_1 bowl_2 - bowl`

    g = re.search(r"\(:goal(.*)", txt, re.S)
    preds = [(p, args.split()) for p, args in re.findall(r"\((\w+)\s+([^()]+)\)", g.group(1) if g else "")]
    return section("fixtures"), section("objects"), preds


def bddl_of(r: dict) -> Path | None:
    f = r.get("init_file") or ""
    if "/init_files/" not in f:
        return None
    p = Path(f.replace("/init_files/", "/bddl_files/").replace(".pruned_init", ".bddl"))
    return p if p.exists() else None


def fixtures(runs: dict[str, dict[tuple, dict]]) -> tuple[dict[str, set[str]], dict[str, dict]]:
    """Per suite: the fixtures are (i) every name declared under (:fixtures) in any bddl of the suite, and (ii) every
    (:objects) name that the suite's goals use only as a destination: it owns the region / is the second argument of an
    On / In goal in some task, and is never the first (manipulated) argument of any goal. The bddl set of a suite is the
    original LIBERO suite (libero_pro_src/bddl_files/<suite>/) plus every bddl the B blocks' episodes ran."""
    files: dict[str, set[Path]] = defaultdict(set)
    for eps in runs.values():
        for (blk, _, _), r in eps.items():
            if blk in B_BLOCKS and (p := bddl_of(r)):
                files[r["suite"]].add(p)
    out, info = {}, {}
    for suite, fs in files.items():
        fs |= set((ORIG_BDDL / suite).glob("*.bddl"))
        fix, objs, first, dest = set(), set(), set(), set()
        for p in sorted(fs):
            fx, ob, preds = parse_bddl(p)
            fix |= fx
            objs |= ob
            names = sorted(fx | ob, key=len, reverse=True)
            owner = lambda a: next((n for n in names if a == n or a.startswith(n + "_")), a)  # noqa: E731
            for pred, args in preds:
                if pred.lower() == "and" or not args:
                    continue
                first.add(owner(args[0]))
                if pred.lower() in ("on", "in") and len(args) > 1:
                    dest.add(owner(args[1]))
        recept = {o for o in objs if o in dest and o not in first}
        out[suite] = (fix | recept) - {"floor"}
        info[suite] = {"n_bddl": len(fs), "bddl_fixtures": sorted(fix - {"floor"}), "receptacles": sorted(recept),
                       "objects": sorted(objs)}  # fmt: skip
    return out, info


def first_object(r: dict) -> str | None:
    """The object of the episode's first interaction, by the event its Reach rule uses: the first close for pick
    tasks (reach_rule first_close), the first object touched (table / floor skipped) for open / push / turn-on tasks
    (reach_rule first_contact), whose gripper need not close on the target at all."""
    if r.get("reach_rule") == "first_contact":
        objs = r.get("first_contact_objects") or ([r["first_contact_object"]] if r.get("first_contact_object") else [])
        objs = [o for o in objs if "table" not in o and "floor" not in o]
        return objs[0] if objs else None
    return r.get("first_close_object")


def first_close_class(r: dict, fix: set[str]) -> str:
    """target iff Reach (PSG reach-2) holds, so the target share equals Reach; otherwise by first_object()."""
    if reached(r):
        return "target"
    o = first_object(r)
    if not o:
        return "none"
    return "fixture" if o in fix else "other"  # the target fixture touched on a wrong part (drawer) falls in fixture


def os_bin_of(eps: dict[tuple, dict]) -> dict[int, str]:
    """OS-G scene (task) -> displacement bin, as guide/displacement.py: median reloc_dist_m over the scene's starts."""
    by: dict[int, list[float]] = defaultdict(list)
    for (blk, t, _), r in eps.items():
        if blk == "OS-G":
            by[t].append(float(r.get("reloc_dist_m") or 0.0))
    out = {}
    for t, ds in by.items():
        d = median(ds)
        out[t] = "training" if d == 0 else next(b for b, lo, hi in OS_BINS if lo <= d < hi)
    return out


# ---------------------------------------------------------------- B
def table_b(runs: dict, fix: dict[str, set[str]]) -> tuple[list[dict], list[str]]:
    rows, unknown = [], defaultdict(int)
    for m in METHODS:
        eps = runs.get(m, {})
        bins = os_bin_of(eps)
        cells: dict[str, list[dict]] = defaultdict(list)
        for (blk, t, _), r in eps.items():
            if blk not in B_BLOCKS:
                continue
            cells[blk if blk != "OS-G" else f"OS-G {bins[t]}"].append(r)
        for cell, rs in cells.items():
            row: dict[str, Any] = {"method": m, "cell": cell, "n": len(rs)}
            cl = [first_close_class(r, fix[r["suite"]]) for r in rs]
            for r, c in zip(rs, cl):
                o = first_object(r)
                if c == "other" and (p := bddl_of(r)) and o not in parse_bddl(p)[1] | parse_bddl(p)[0]:
                    unknown[f"{cell}:{o}"] += 1
            for c in CLASSES:
                idx = [i for i, x in enumerate(cl) if x == c]
                row[f"{c}_n"] = len(idx)
                row[f"{c}_pct"] = 100 * len(idx) / len(rs)
                row[f"{c}_succ_n"] = sum(bool(rs[i]["success"]) for i in idx)
                row[f"{c}_succ_pct"] = 100 * row[f"{c}_succ_n"] / len(idx) if idx else None
            row["succ_pct"] = 100 * sum(bool(r["success"]) for r in rs) / len(rs)
            fc = [r for r in rs if r.get("reach_rule") == "first_contact"]
            row["first_contact_rule_n"] = len(fc)  # tasks whose Reach uses the first contact (open / turn / push)
            row["reach_pct"] = 100 * sum(bool(reached(r)) for r in rs) / len(rs)  # = target_pct by construction
            rows.append(row)
    order = list(B_BLOCKS[:3]) + [f"OS-G {b}" for b in ("training", *(b for b, _, _ in OS_BINS))] + list(B_BLOCKS[4:])
    rows.sort(key=lambda r: (order.index(r["cell"]), METHODS.index(r["method"])))
    return rows, [f"{k} ({v})" for k, v in sorted(unknown.items())]


def md_b(rows: list[dict]) -> str:
    lab = {"PP-O": "PRO Position Object", "PP-G": "PRO Position Goal", "PP-S": "PRO Position Spatial", "CF-S": "LIBERO-CF Spatial",
           "CF-O": "LIBERO-CF Object", "CF-OOD": "LIBERO-CF OOD"}  # fmt: skip
    out = []
    cur = None
    for r in rows:
        if r["cell"] != cur:
            cur = r["cell"]
            name = lab.get(cur, cur.replace("OS-G", "Target Displacement").replace("training", "학습 위치"))
            out += ["", f"#### {name}", "",
                    "| 방법 | n | 첫 상호작용: target | 다른 물체 | fixture | 상호작용 없음 | 성공률 | 성공률 / target | / 다른 물체 | / fixture | / 없음 |",
                    "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        f = lambda c: "-" if r[f"{c}_succ_pct"] is None else f"{r[f'{c}_succ_pct']:.1f} ({r[f'{c}_succ_n']}/{r[f'{c}_n']})"  # noqa: E731
        out.append(f"| {NAMES[r['method']]} | {r['n']} | " + " | ".join(f"{r[f'{c}_pct']:.1f}" for c in CLASSES)
                   + f" | {r['succ_pct']:.1f} | " + " | ".join(f(c) for c in CLASSES) + " |")
    return "\n".join(out)


# ---------------------------------------------------------------- G
def mcnemar(b: int, c: int) -> float:
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def boot_parts(d_by_task: dict[int, list[int]], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """One block: per-rep (sum of resampled paired differences, count). Tasks drawn with replacement, then each drawn
    task's start states drawn with replacement."""
    tasks = sorted(d_by_task)
    lens = np.array([len(d_by_task[t]) for t in tasks])
    M = int(lens.max())
    pad = np.zeros((len(tasks), M))
    for i, t in enumerate(tasks):
        pad[i, : lens[i]] = d_by_task[t]
    ti = rng.integers(0, len(tasks), size=(N_BOOT, len(tasks)))
    li = lens[ti]  # (R, nt)
    si = (rng.random((N_BOOT, len(tasks), M)) * li[..., None]).astype(int)
    valid = np.arange(M)[None, None, :] < li[..., None]
    vals = pad[ti[..., None], si] * valid
    return vals.sum(axis=(1, 2)), valid.sum(axis=(1, 2)).astype(float)


def table_g(runs: dict) -> list[dict]:
    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    for a, b in COMPARE:
        A, B = runs.get(a, {}), runs.get(b, {})
        for metric in ("succ", "reach"):
            val = (lambda r: bool(r["success"])) if metric == "succ" else reached
            per_block: dict[str, dict[int, list[int]]] = {}
            stats: dict[str, tuple] = {}
            for blk in BLOCK_ORDER:
                ks = [k for k in A if k[0] == blk and k in B]
                pairs = [(val(A[k]), val(B[k]), k[1]) for k in ks]
                pairs = [(x, y, t) for x, y, t in pairs if x is not None and y is not None]
                if not pairs:
                    continue
                d: dict[int, list[int]] = defaultdict(list)
                for x, y, t in pairs:
                    d[t].append(int(x) - int(y))
                per_block[blk] = d
                gain = sum(x and not y for x, y, _ in pairs)
                loss = sum(y and not x for x, y, _ in pairs)
                stats[blk] = (len(pairs), sum(x for x, _, _ in pairs), sum(y for _, y, _ in pairs), gain, loss)
            parts = {blk: boot_parts(d, rng) for blk, d in per_block.items()}
            for blk, (n, sa, sb, gain, loss) in stats.items():
                s, c = parts[blk]
                diff = s / c
                rows.append({"a": a, "b": b, "metric": metric, "row": blk, "pooled": False, "n": n, "a_pct": 100 * sa / n,
                             "b_pct": 100 * sb / n, "diff_pp": 100 * (sa - sb) / n, "gain": gain, "loss": loss,
                             "p": mcnemar(gain, loss), "ci_lo": 100 * np.percentile(diff, 2.5),
                             "ci_hi": 100 * np.percentile(diff, 97.5), "n_tasks": len(per_block[blk])})  # fmt: skip
            for g, blks in GROUPS.items():
                have = [x for x in blks if x in stats]
                if len(have) != len(blks):
                    continue
                n, sa, sb, gain, loss = (sum(stats[x][i] for x in have) for i in range(5))
                s = sum(parts[x][0] for x in have)
                c = sum(parts[x][1] for x in have)
                rows.append({"a": a, "b": b, "metric": metric, "row": g, "pooled": True, "n": n, "a_pct": 100 * sa / n,
                             "b_pct": 100 * sb / n, "diff_pp": 100 * (sa - sb) / n, "gain": gain, "loss": loss,
                             "p": mcnemar(gain, loss), "ci_lo": 100 * np.percentile(s / c, 2.5),
                             "ci_hi": 100 * np.percentile(s / c, 97.5), "n_tasks": sum(len(per_block[x]) for x in have)})  # fmt: skip
    for metric in ("succ", "reach"):
        for pooled in (False, True):
            sel = [r for r in rows if r["metric"] == metric and r["pooled"] == pooled]
            for r, q in zip(sel, holm([r["p"] for r in sel])):
                r["p_holm"] = q
    return rows


def md_g(rows: list[dict]) -> str:
    out = []
    for a, b in COMPARE:
        out += ["", f"#### {NAMES[a]} vs {NAMES[b]}", "",
                "| 블록 | 지표 | n 쌍 | " + f"{NAMES[a]} % | {NAMES[b]} % | 차이 %p [95% CI] | +/− | McNemar p | Holm p |",
                "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        sel = [r for r in rows if r["a"] == a and r["b"] == b]
        sel.sort(key=lambda r: (r["pooled"], BLOCK_ORDER.index(r["row"]) if not r["pooled"] else list(GROUPS).index(r["row"]),
                                r["metric"] != "succ"))  # fmt: skip
        for r in sel:
            name = f"**{r['row']} (pooled)**" if r["pooled"] else r["row"]
            out.append(f"| {name} | {'성공' if r['metric'] == 'succ' else 'Reach'} | {r['n']} | {r['a_pct']:.1f} | {r['b_pct']:.1f} | "
                       f"{r['diff_pp']:+.1f} [{r['ci_lo']:+.1f}, {r['ci_hi']:+.1f}] | +{r['gain']}/−{r['loss']} | "
                       f"{r['p']:.2g} | {r['p_holm']:.2g} |")  # fmt: skip
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=Path("/outputs/VLA-MI/paper_eval"))
    ap.add_argument("--starts", default="0-49")
    a = ap.parse_args()
    lo, _, hi = a.starts.partition("-")
    starts = set(range(int(lo), int(hi or lo) + 1))
    tag = a.starts.replace("-", "_")
    a.out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(a.root, starts)
    print({m: len(v) for m, v in runs.items()})
    fix, info = fixtures(runs)
    (a.out / "fixtures_by_suite.json").write_text(json.dumps(info, indent=1))
    for s, f in fix.items():
        print(f"fixtures {s}: {sorted(f)}")
    brows, unknown = table_b(runs, fix)
    if unknown:
        print("first-close objects not declared in the episode's bddl:", unknown)
    grows = table_g(runs)
    for name, rows in ((f"B_taxonomy_starts{tag}", brows), (f"G_mcnemar_starts{tag}", grows)):
        with open(a.out / f"{name}.csv", "w") as fh:
            w = csv.DictWriter(fh, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (a.out / f"B_taxonomy_starts{tag}.md").write_text(md_b(brows) + "\n")
    (a.out / f"G_mcnemar_starts{tag}.md").write_text(md_g(grows) + "\n")
    print(md_b(brows))
    print(md_g(grows))


if __name__ == "__main__":
    main()
