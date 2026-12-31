"""PoC v2 ("comp" set, VLA-paper design in /outputs/VLA-vlm-info/paper_analysis/poc_v2): manifest.json → poc2.yaml.
One battery job per (block, task) with that task's even start states, PSG protocol (seed 7; 5 actions per query is
set by run_poc2.sh). Usage: python build_battery.py [--subsets VG_sel,PSG_out] [--out poc2.yaml]"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CF = {"CF-S", "CF-O", "CF-OOD"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", default="")
    ap.add_argument("--out", default=str(HERE / "poc2.yaml"))
    a = ap.parse_args()
    man = json.load(open(HERE / "manifest.json"))
    keep = set(a.subsets.split(",")) if a.subsets else None
    rows = [m for m in man if keep is None or m["subset"] in keep]
    lines = [
        f"description: PoC v2 comp set (VLA-paper design 2026-12-31) - {len(rows)} tasks / "
        f"{sum(len(m['inits']) for m in rows)} episodes{' (' + a.subsets + ')' if keep else ''}; even start states "
        "of the formal PSG runs (tasks chosen on odd ones), seed 7; one job per (block, task)",
        "defaults:",
        "  seed: 7",
        "jobs:",
    ]
    for m in rows:
        bench = "psg_block_cf" if m["block"] in CF else "psg_block"
        st = ",".join(str(i) for i in m["inits"])
        lines.append(f"  - {{benchmark: {bench}, suite: {m['block']}, perturbation: psg, tasks: '{m['task']}', "
                     f"start_states: '{st}', id_suffix: t{m['task']}}}")
    Path(a.out).write_text("\n".join(lines) + "\n")
    print(a.out, len(rows), "jobs", sum(len(m["inits"]) for m in rows), "episodes")


if __name__ == "__main__":
    main()
