"""Download a contiguous episode range of lerobot/droid_1.0.1 (meta-referenced files only) (T060).

    PYTHONPATH=src python scripts/shortcut/droid/download.py --episodes 0-499

LeRobotDataset(episodes=...) fetches meta/ and only the data/video files that hold the selected episodes
(never a whole-repo snapshot: the repo has orphan files with duplicated episode indices).
Ranges are fetched one call at a time; a later range may lie in files that are not on disk yet.
"""

from __future__ import annotations

import argparse
import time

DROID_REPO = "lerobot/droid_1.0.1"
DROID_REVISION = "71da9dc"  # feasibility.md; resolved to the full sha at download time
DROID_ROOT = "/data0/woosung/datasets/VLA-shortcut-exps/droid/droid_1.0.1"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", default="0-499")
    ap.add_argument("--root", default=DROID_ROOT)
    args = ap.parse_args()
    a, b = (int(x) for x in args.episodes.split("-"))
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    t0 = time.time()
    # force_cache_sync: skip the local-cache read, which raises (not FileNotFoundError) when the local data files
    # hold none of the requested episodes; snapshot_download still skips files already on disk
    ds = LeRobotDataset(DROID_REPO, root=args.root, episodes=list(range(a, b + 1)), force_cache_sync=True)
    print(f"DONE episodes {a}-{b}: {ds.num_episodes} eps, {ds.num_frames} frames, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
