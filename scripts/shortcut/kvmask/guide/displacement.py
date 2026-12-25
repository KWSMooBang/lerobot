"""PSG (arXiv 2611.32206) Table 2: Reach / Success by target displacement on block OS-G (run_os.sh, run ids psgos-<m>).

A scene (task of the block = one of 3 LIBERO-Goal tasks × one place) is binned by the distance its requested object was
moved (episode field reloc_dist_m = |place xy − start-state xy|, median over the scene's start states): < 20 cm,
20–30 cm, > 30 cm; the training place (distance 0) is listed separately. Reach as reach.py (PSG reach-2).

  python displacement.py [--root /outputs/.../kvmask/guide/pro] [--methods pi0,base,cag,psg,cflow,wback]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from reach import reached

BINS = (("<20 cm", 0.0, 0.20), ("20–30 cm", 0.20, 0.30), (">30 cm", 0.30, 9.9))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/outputs/VLA-activation-masking-train/kvmask/guide/pro")
    ap.add_argument("--methods", default="pi0,base,cag,psg,cflow,wback")
    a = ap.parse_args()
    rows = []
    for m in a.methods.split(","):
        eps = []
        for f in (Path(a.root) / "runs" / f"psgos-{m}").glob("jobs/psg-OS-G/episodes.jsonl"):
            eps += [json.loads(x) for x in f.read_text().splitlines()]
        if not eps:
            continue
        by_scene: dict[int, list] = defaultdict(list)
        for r in eps:
            by_scene[r["task_id"]].append(r)
        cells: dict[str, list] = defaultdict(list)
        scenes: dict[str, list] = defaultdict(list)
        for t, rs in sorted(by_scene.items()):
            d = median(float(r.get("reloc_dist_m") or 0.0) for r in rs)
            name = "training" if d == 0 else next(b for b, lo, hi in BINS if lo <= d < hi)
            scenes[name].append(f"t{t}:{d:.2f}")
            cells[name] += [(bool(reached(r)), bool(r["success"])) for r in rs]
        out = {"method": m, "n": len(eps)}
        for name in ("training", *(b for b, _, _ in BINS)):
            c = cells.get(name, [])
            out[name] = (round(100 * sum(x for x, _ in c) / len(c), 1), round(100 * sum(y for _, y in c) / len(c), 1),
                         len(c)) if c else None
        rows.append((out, scenes))
    print("| Method | n | " + " | ".join(f"{b} R | {b} S" for b, _, _ in BINS) + " | training R | training S |")
    print("|---" * (2 + 2 * len(BINS) + 2) + "|")
    for out, _ in rows:
        cells = [out[b] for b, _, _ in BINS] + [out["training"]]
        txt = " | ".join(f"{c[0]} | {c[1]}" if c else "- | -" for c in cells)
        print(f"| {out['method']} | {out['n']} | {txt} |")
    if rows:
        print("\nscenes (task: median displacement m) per bin, first method:")
        for k, v in rows[0][1].items():
            print(f"  {k}: {len(v)} scenes, episodes {sum(1 for _ in v) * 10}  {' '.join(v)}")


if __name__ == "__main__":
    main()
