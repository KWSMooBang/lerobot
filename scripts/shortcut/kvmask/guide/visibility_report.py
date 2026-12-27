"""Reach / Success by target visibility at the first policy observation (visibility.py output), per method.

Episodes: the protocol runs (psg-/psg2-/psg3- for LIBERO and LIBERO-PRO blocks, psgos- for OS-G; a later prefix replaces
whole blocks), joined on (block, task, start state). Wrist bins by the target's wrist-camera pixels (of 256²):
none = 0, small = 1–499, large ≥ 500.

  python visibility_report.py --vis <dir>/visibility.jsonl [--methods base,psg,cflow,wback,ko_wall,kow_vg_g075]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from reach import reached

NAMES = {"pi0": "π0", "base": "π0.5", "cag": "CAG", "psg": "PSG", "cflow": "ContrastFlow", "wback": "Write-Back",
         "ko_wall": "ko_wall", "kow_vg_g075": "kow_vg"}
BINS = (("none (0 px)", 0, 1), ("small (1–499 px)", 1, 500), ("large (≥500 px)", 500, 10**9))
GROUPS = {"LIBERO-PRO Position (O+G+S)": ("PP-O", "PP-G", "PP-S"), "Position Object": ("PP-O",),
          "Position Goal": ("PP-G",), "Position Spatial": ("PP-S",), "Target Displacement (OS-G)": ("OS-G",),
          "LIBERO (O+G+S, reference)": ("L-O", "L-G", "L-S")}


def load_method(root: Path, m: str) -> dict[tuple, dict]:
    out: dict[tuple, dict] = {}
    for pre in ("psg-", "psg2-", "psg3-", "psgos-"):
        p = root / "runs" / f"{pre}{m}"
        new = {}
        for f in p.glob("jobs/psg-*/episodes.jsonl"):
            for line in f.read_text().splitlines():
                r = json.loads(line)
                new[(r["block"], r["task_id"], r["init_idx"])] = (bool(reached(r)), bool(r["success"]))
        blocks = {k[0] for k in new}
        for k in [k for k in out if k[0] in blocks]:
            del out[k]
        out.update(new)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/outputs/VLA-activation-masking-train/kvmask/guide/pro")
    ap.add_argument("--vis", required=True)
    ap.add_argument("--methods", default="base,psg,cflow,wback,ko_wall,kow_vg_g075")
    a = ap.parse_args()
    vis = {}
    for line in Path(a.vis).read_text().splitlines():
        r = json.loads(line)
        vis[(r["block"], r["task_id"], r["init_idx"])] = r
    runs = {m: load_method(Path(a.root), m) for m in a.methods.split(",")}

    def wbin(px: int) -> str:
        return next(n for n, lo, hi in BINS if lo <= px < hi)

    # share of episodes per bin
    print("## Target pixels in the wrist view at the first observation (share of episodes)\n")
    print("| Benchmark | n | " + " | ".join(n for n, _, _ in BINS) + " | median wrist px | median agentview px |")
    print("|---" * (len(BINS) + 4) + "|")
    for g, blocks in GROUPS.items():
        vs = [v for k, v in vis.items() if k[0] in blocks]
        if not vs:
            continue
        cnt = defaultdict(int)
        for v in vs:
            cnt[wbin(v["wrist_px"])] += 1
        med = lambda xs: sorted(xs)[len(xs) // 2]  # noqa: E731
        print(f"| {g} | {len(vs)} | " + " | ".join(f"{100 * cnt[n] / len(vs):.1f}" for n, _, _ in BINS)
              + f" | {med([v['wrist_px'] for v in vs])} | {med([v['agent_px'] for v in vs])} |")

    for g, blocks in GROUPS.items():
        keys = [k for k in vis if k[0] in blocks]
        if not keys:
            continue
        print(f"\n## {g}: Reach / Success by wrist visibility of the target\n")
        print("| Method | " + " | ".join(n for n, _, _ in BINS) + " |")
        print("|---" * (len(BINS) + 1) + "|")
        for m, ep in runs.items():
            cells = []
            for n, _, _ in BINS:
                ks = [k for k in keys if k in ep and wbin(vis[k]["wrist_px"]) == n]
                if not ks:
                    cells.append("–")
                    continue
                rch = 100 * sum(ep[k][0] for k in ks) / len(ks)
                suc = 100 * sum(ep[k][1] for k in ks) / len(ks)
                cells.append(f"{rch:.1f} / {suc:.1f} (n={len(ks)})")
            if any(c != "–" for c in cells):
                print(f"| {NAMES.get(m, m)} | " + " | ".join(cells) + " |")
    extra(vis, runs)


def extra(vis: dict, runs: dict) -> None:
    """Within-benchmark tertiles of the target's wrist pixels, and whether the target is the most visible movable
    object in the wrist view (rank 1 by pixels among the scene's movable objects)."""
    for g, blocks in GROUPS.items():
        keys = sorted(k for k in vis if k[0] in blocks)
        if not keys:
            continue
        px = sorted(vis[k]["wrist_px"] for k in keys)
        t1, t2 = px[len(px) // 3], px[2 * len(px) // 3]

        def tert(k: tuple) -> str:
            v = vis[k]["wrist_px"]
            return "low" if v < t1 else ("mid" if v < t2 else "high")

        def rank1(k: tuple) -> str:
            r = vis[k]
            tgt = [t.split(":")[0] for t in (r["reach_target"] or [])]
            objs = r["wrist_objects"]
            mine = max((objs.get(t, 0) for t in tgt), default=0)
            others = max((v for o, v in objs.items() if o not in tgt), default=0)
            return "target largest" if mine >= others else "other object larger"

        for title, fn, labels in ((f"wrist-pixel tertile (cuts {t1}, {t2} px)", tert, ("low", "mid", "high")),
                                  ("most visible movable object in the wrist view", rank1,
                                   ("target largest", "other object larger"))):
            print(f"\n## {g}: Reach / Success by {title}\n")
            print("| Method | " + " | ".join(labels) + " |")
            print("|---" * (len(labels) + 1) + "|")
            for m, ep in runs.items():
                cells = []
                for lab in labels:
                    ks = [k for k in keys if k in ep and fn(k) == lab]
                    cells.append(f"{100 * sum(ep[k][0] for k in ks) / len(ks):.1f} / "
                                 f"{100 * sum(ep[k][1] for k in ks) / len(ks):.1f} (n={len(ks)})" if ks else "–")
                if any(c != "–" for c in cells):
                    print(f"| {NAMES.get(m, m)} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
