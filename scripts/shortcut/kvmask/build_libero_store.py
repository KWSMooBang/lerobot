"""Pack HuggingFaceVLA/libero (the openpi pi05_libero training data: 1,693 episodes, 273,465 frames, 40 tasks) into a
random-access store for the KV-masking training (train_kvmask.py).

Sources (local; HuggingFaceVLA/libero rev 86958911): hf_libero/data (377 files; file-041 is truncated → the Hub copy
in hf_fix/), hf_goal_obj/data (35 files fetched 2026-12-19). Frames are deduplicated on (episode, frame). The data
files' task_index does not follow meta/tasks: each episode's task comes from meta/episodes (as in mt0c_est).

Output <STORE>/:
  images.bin           PNG/JPEG bytes as stored (agentview, wrist per frame), concatenated
  index.npz            per frame (sorted by episode, frame): off_img, len_img, off_wr, len_wr (int64), episode,
                       frame, task (int32), state (N, 8) float32, action (N, 7) float32; tasks (40 strings);
                       ep_start, ep_len per episode
"""

from __future__ import annotations

import glob
from pathlib import Path

import numpy as np

SRC = Path("/data0/woosung/datasets/VLA-shortcut-exps/libero")
FILES = [*sorted(glob.glob(str(SRC / "hf_libero/data/chunk-000/*.parquet"))),
         *sorted(glob.glob(str(SRC / "hf_goal_obj/data/chunk-000/*.parquet"))),
         "/data3/woosung/datasets/VLA-shortcut-exps/libero/hf_fix/data/chunk-000/file-041.parquet"]
EPISODES = SRC / "meta_dl/meta/episodes/chunk-000/file-000.parquet"
STORE = Path("/data3/woosung/datasets/VLA-shortcut-exps/libero/kvmask_store")


def main() -> None:
    import pandas as pd
    import pyarrow.parquet as pq

    STORE.mkdir(parents=True, exist_ok=True)
    eps = pd.read_parquet(EPISODES)
    ep_task_str = {int(r.episode_index): str(r.tasks[0]) for r in eps.itertuples()}
    tasks = sorted(set(ep_task_str.values()))
    ep_task = {e: tasks.index(t) for e, t in ep_task_str.items()}
    ep_len = {int(r.episode_index): int(r.length) for r in eps.itertuples()}
    seen: set[tuple[int, int]] = set()
    recs: list[tuple] = []
    off = 0
    with open(STORE / "images.bin.tmp", "wb") as out:
        for i, f in enumerate(FILES):
            try:
                t = pq.read_table(f).to_pandas()
            except Exception as e:  # noqa: BLE001
                print(f"[skip] {f}: {str(e)[:80]}", flush=True)
                continue
            for r in t.itertuples(index=False):
                key = (int(r.episode_index), int(r.frame_index))
                if key in seen:
                    continue
                seen.add(key)
                im = r[t.columns.get_loc("observation.images.image")]["bytes"]
                wr = r[t.columns.get_loc("observation.images.image2")]["bytes"]
                out.write(im)
                out.write(wr)
                st = np.asarray(r[t.columns.get_loc("observation.state")], np.float32)
                ac = np.asarray(r[t.columns.get_loc("action")], np.float32)
                recs.append((key[0], key[1], off, len(im), off + len(im), len(wr), st, ac))
                off += len(im) + len(wr)
            print(f"{i + 1}/{len(FILES)} {Path(f).name} frames {len(recs)}", flush=True)
    recs.sort(key=lambda x: (x[0], x[1]))
    e = np.array([x[0] for x in recs], np.int32)
    fr = np.array([x[1] for x in recs], np.int32)
    n_ep = int(e.max()) + 1
    lens = np.bincount(e, minlength=n_ep)
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    for ep in range(n_ep):  # every episode complete and contiguous
        assert lens[ep] == ep_len[ep], (ep, lens[ep], ep_len[ep])
        assert (fr[starts[ep]: starts[ep] + lens[ep]] == np.arange(lens[ep])).all(), ep
    np.savez(STORE / "index.npz",
             off_img=np.array([x[2] for x in recs], np.int64), len_img=np.array([x[3] for x in recs], np.int64),
             off_wr=np.array([x[4] for x in recs], np.int64), len_wr=np.array([x[5] for x in recs], np.int64),
             episode=e, frame=fr, task=np.array([ep_task[int(x)] for x in e], np.int32),
             state=np.stack([x[6] for x in recs]), action=np.stack([x[7] for x in recs]),
             tasks=np.array(tasks), ep_start=starts, ep_len=lens)
    (STORE / "images.bin.tmp").replace(STORE / "images.bin")
    print(f"done: {len(recs)} frames, {n_ep} episodes, {len(tasks)} tasks, {off / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
