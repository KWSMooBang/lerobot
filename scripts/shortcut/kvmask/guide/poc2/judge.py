"""PoC v2 judge: success per subset for the references (formal runs, kowvg_gap/load.py precedence: psg < psg2 < psg3 <
psg4, CF from psgcf < psgcf2, jobs with < 200 episodes skipped) and for each candidate run (runs/<rid>/jobs/psg-<blk>-t<k>),
with paired McNemar vs kow_vg_g075 and vs psg per subset (exact two-sided). Episodes a candidate has not finished are
left out of its pairs (n shown).
  python judge.py poc2-<cfg> [poc2-<cfg2> ...] [--ref <name>=<rid> ...] [--csv out.csv]
  --ref kow_vg_rerun=poc2-kow_vg_g075 treats a PoC rerun as an extra row (and reports its agreement with the formal run)."""
import argparse
import glob
import json
from collections import defaultdict
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = "/outputs/VLA-activation-masking-train/kvmask/guide/pro/runs"
REFS = ["base", "ko_img", "ko_wall", "kow_vg_g075", "psg"]
ORDER = ["VG_sel", "VG_exec", "PSG_out", "PSG_in", "PSG_exec", "EXEC_LIB", "GUARD", "GUARD_LIB", "PROBE"]
GOAL = {"VG_sel": "≈ kow_vg", "VG_exec": "≈ kow_vg", "PSG_out": "≈ psg", "PSG_in": "≈ psg", "PSG_exec": "≈ psg",
        "EXEC_LIB": "≥ psg", "GUARD": "no loss", "GUARD_LIB": "no loss", "PROBE": "> 0"}


def formal() -> dict:
    E: dict = defaultdict(dict)  # m -> (block, task, init) -> success
    for m in REFS:
        for pre in ["psg", "psg2", "psg3", "psg4", "psgcf", "psgcf2"]:
            for f in sorted(glob.glob(f"{R}/{pre}-{m}/jobs/psg-*/episodes.jsonl")):
                bl = f.split("/jobs/psg-")[1].split("/")[0]
                es = [json.loads(x) for x in open(f) if x.strip()]
                es = [e for e in es if e.get("repeat_idx", 0) == 0]
                if len(es) < 200:
                    continue
                for e in es:
                    E[m][(bl, e["task_id"], e["init_idx"])] = bool(e["success"])
    return E


def run(rid: str) -> dict:
    out = {}
    for f in glob.glob(f"{R}/{rid}/jobs/psg-*/episodes.jsonl"):
        bl = f.split("/jobs/psg-")[1].split("/")[0].rsplit("-t", 1)[0]
        for x in open(f):
            if x.strip():
                e = json.loads(x)
                out[(bl, e["task_id"], e["init_idx"])] = bool(e["success"])
    return out


def mcn(a: dict, b: dict, ks: list) -> tuple:
    x = sum(a[k] and not b[k] for k in ks)
    y = sum(b[k] and not a[k] for k in ks)
    n = x + y
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)
    return x, y, p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--ref", action="append", default=[])
    ap.add_argument("--csv", default="")
    ap.add_argument("--vg", default="", help="PoC rerun of kow_vg_g075 (run id): the primary kow_vg reference")
    ap.add_argument("--psg", default="", help="PoC rerun of psg (run id): the primary psg reference")
    a = ap.parse_args()
    man = json.load(open(HERE / "manifest.json"))
    sub: dict = defaultdict(list)
    for m in man:
        for i in m["inits"]:
            sub[m["subset"]].append((m["block"], m["task"], i))
    E = formal()
    allk = {k for v in sub.values() for k in v}
    miss = {m: sum(k not in E[m] for s in sub.values() for k in s) for m in REFS}
    if any(miss.values()):
        print("WARNING formal episodes missing:", miss)
    cands = [(r, r) for r in a.runs] + [tuple(x.split("=", 1)) for x in a.ref]
    C = {name: run(rid) for name, rid in cands}
    # primary references: the PoC reruns when given (same in-env history as the candidates), else the formal runs
    VG = run(a.vg) if a.vg else E["kow_vg_g075"]
    PS = run(a.psg) if a.psg else E["psg"]
    tag_vg = f"rerun {a.vg}" if a.vg else "formal"
    tag_ps = f"rerun {a.psg}" if a.psg else "formal"
    for nm, D, m in (("kow_vg rerun", VG if a.vg else None, "kow_vg_g075"), ("psg rerun", PS if a.psg else None, "psg")):
        if D is None:
            continue
        print(f"{nm}: {len(D)} ep; per subset rerun vs formal (succ, agreement):")
        for s_ in ORDER + ["all"]:
            ks = [k for k in ([k for ss in ORDER for k in sub[ss]] if s_ == "all" else sub[s_]) if k in D and k in E[m]]
            if ks:
                print(f"  {s_:10s} {len(ks):4d}  rerun {sum(D[k] for k in ks):4d}  formal {sum(E[m][k] for k in ks):4d}  "
                      f"agree {sum(D[k] == E[m][k] for k in ks)}/{len(ks)}")
    print(f"primary references: kow_vg = {tag_vg}, psg = {tag_ps}")
    rows = []
    hdr = f"{'subset':10s} {'n':>4s} | " + " ".join(f"{m[:7]:>7s}" for m in REFS) + " | goal"
    print(hdr)
    tot = defaultdict(int)
    for s in ORDER + ["all"]:
        ks = [k for ss in ORDER for k in sub[ss]] if s == "all" else sub[s]
        v = [sum(E[m].get(k, False) for k in ks) for m in REFS]
        print(f"{s:10s} {len(ks):4d} | " + " ".join(f"{x:7d}" for x in v) + f" | {GOAL.get(s, '')}")
    for name, D in C.items():
        print(f"\n== {name} ==  ({len(D)} / {sum(len(v) for v in sub.values())} episodes)")
        print(f"{'subset':10s} {'n':>4s} {'succ':>5s} | {'kow_vg':>6s} {'w:l vs vg':>10s} {'p':>7s} | {'psg':>4s} "
              f"{'w:l vs psg':>10s} {'p':>7s} | goal")
        for s in ORDER + ["all"]:
            ks0 = [k for ss in ORDER for k in sub[ss]] if s == "all" else sub[s]
            ks = [k for k in ks0 if k in D and k in VG and k in PS]
            if not ks:
                continue
            sv, sp = sum(VG[k] for k in ks), sum(PS[k] for k in ks)
            xv, yv, pv = mcn(D, VG, ks)
            xp, yp, pp = mcn(D, PS, ks)
            sc = sum(D[k] for k in ks)
            print(f"{s:10s} {len(ks):4d} {sc:5d} | {sv:6d} {f'{xv}:{yv}':>10s} {pv:7.3g} | {sp:4d} {f'{xp}:{yp}':>10s} "
                  f"{pp:7.3g} | {GOAL.get(s, '')}")
            rows.append({"run": name, "subset": s, "n": len(ks), "succ": sc, "kow_vg": sv, "w_vg": xv, "l_vg": yv,
                         "p_vg": pv, "psg": sp, "w_psg": xp, "l_psg": yp, "p_psg": pp})
        for m in REFS:  # agreement with each formal reference (a rerun of m should agree ≈ 95 %)
            ks = [k for k in D if k in E[m] and k in allk]
            if ks:
                ag = sum(D[k] == E[m][k] for k in ks)
                tot[(name, m)] = ag
        print("agreement with formal:", " ".join(f"{m} {tot[(name, m)]}/{len([k for k in D if k in E[m] and k in allk])}"
                                                 for m in REFS))
    if a.csv and rows:
        import csv

        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
