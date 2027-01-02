"""VLA-eval's policy server with SC_OBS_DUMP widened to every query (T112 stage 0 frames).

VLA-eval's engine dumps an episode's wire observations only up to the query whose chunk issued the first gripper close
(cap 12). Here, without touching VLA-eval's files, the same server runs with two runtime patches:
  - Episode.first_close_q reads as −1 for the dump condition, so every query is appended; the real first-close
    query index is kept in Episode._fcq;
  - Engine._write_dump writes every dumped query (no cap) plus first_close_q = _fcq, to <seed>_<sha1(instruction)[:8]>.npz
    (one server runs several blocks whose task / start state, hence seed, coincide; their instructions differ).
Everything else (batched inference, per-episode noise, SC_GUIDE) is VLA-eval's code as is.
Run with VLA-eval's venv python, same arguments as serve/policy_server.py.
"""

import hashlib
import sys
from pathlib import Path

import numpy as np

SERVE = Path("/workspace/VLA-eval/scripts/shortcut/serve")
sys.path[:0] = [str(SERVE.parent), str(SERVE)]

import engine  # noqa: E402


class EpisodeAll(engine.Episode):
    @property
    def first_close_q(self) -> int:
        return -1  # engine dumps while this is < 0: every query

    @first_close_q.setter
    def first_close_q(self, v: int) -> None:
        if not hasattr(self, "_fcq") or (v >= 0 and self._fcq < 0):
            self._fcq = int(v)


def write_dump_all(self, ep) -> None:  # noqa: ANN001
    out = Path(self.obs_dump)
    out.mkdir(parents=True, exist_ok=True)
    d = ep.dump
    f = out / f"{ep.seed}_{hashlib.sha1(ep.instruction.encode()).hexdigest()[:8]}.npz"
    k = 1
    while f.exists():  # never overwrite (a repeated episode keeps both)
        f = f.with_name(f"{f.stem.split('.')[0]}.{k}.npz")
        k += 1
    np.savez_compressed(
        f, query=np.array([x[0] for x in d]),
        t=np.array([x[0] * self.n for x in d]), image=np.stack([x[1]["image"] for x in d]),
        image2=np.stack([x[1]["image2"] for x in d]), state=np.stack([x[1]["state"] for x in d]),
        instruction=ep.instruction, seed=ep.seed, first_close_q=ep._fcq, n_queries=ep.calls)


engine.Episode = EpisodeAll
engine.Engine._write_dump = write_dump_all

import policy_server  # noqa: E402

if __name__ == "__main__":
    policy_server.main(sys.argv[1:])
