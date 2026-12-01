"""T043 mid-episode instruction switch (bench/ours/schedule.py + ours worker), CPU only.

    uv run --extra shortcut-bench --extra libero --extra test pytest scripts/shortcut/tests/test_instr_switch.py -q

- no schedule: the worker loop sends the variant sentence at every call, calls every n_action_steps, and
  executes exactly the returned chunks (the behaviour before T043)
- with a schedule: the prompt changes exactly once, on the step the target has been held hold_steps steps;
  the rest of that chunk is dropped and the policy is called at once; the new sentence stays after a drop
- another object held first does not fire it; a target never held → no switch, first sentence throughout
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("websockets")
pytest.importorskip("msgpack")

SHORTCUT = Path(__file__).resolve().parents[1]
sys.path[:0] = [p for p in (str(SHORTCUT), str(SHORTCUT / "parallel")) if p not in sys.path]

from bench.ours import worker  # noqa: E402
from bench.ours.schedule import GraspSwitch, InstructionSchedule, first_hold  # noqa: E402
from common import Variant  # noqa: E402
from mock_backend import MockEnv  # noqa: E402

N = 10  # n_action_steps
MAX_STEPS = 60


class FakeClient:
    """Records every call; the chunk depends on the call index and the sentence (so a dropped or re-sent chunk
    shows up in the executed actions)."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, str]] = []
        self.chunks: list[np.ndarray] = []
        self.reset_instr: str | None = None
        self.server_ms = 0.0

    def reset(
        self, eid: str, seed: int, instr: str, record_key: str | None = None, record_meta: Any = None
    ) -> None:
        self.reset_instr = instr
        self.record_meta = record_meta

    def infer(self, eid: str, obs: dict[str, np.ndarray], instr: str, step: bool = False) -> np.ndarray:
        k = len(self.calls)
        self.calls.append((k, instr))
        code = sum(map(ord, instr)) % 97
        c = np.zeros((N, 7), np.float32)
        c[:, 0] = k + np.arange(N) / 100
        c[:, 1] = code
        self.chunks.append(c)
        return c.copy()

    def end(self, eid: str) -> None:
        return None


def scripted_probe(script: dict[int, str]) -> Any:
    """probe_cls whose grasp string at env step index i (0-based) is script.get(i, '')."""

    class Probe:
        def __init__(self, env: Any) -> None:
            self.i = 0

        def __call__(self) -> tuple[list[str], list[str]]:
            g = script.get(self.i, "")
            self.i += 1
            held = [x for x in g.split("|") if x]
            return held, held

    return Probe


def run(sched: InstructionSchedule | None, script: dict[int, str]) -> tuple[FakeClient, dict[str, Any]]:
    env = MockEnv({"task_id": 1, "original": "put the bowl on the stove", "bddl": "mock"}, MAX_STEPS)
    instr = sched.first if sched else "put the wine bottle on the stove"
    v = Variant("custom", "g08", instr, None, {})
    unit = {"unit_id": "u", "suite": "libero_goal", "task_id": 1, "repeat_idx": 0, "job_id": "j",
            "max_steps": MAX_STEPS, "run": {"tag": "t"}, "requires_step": False}  # fmt: skip
    cl = FakeClient()
    res = worker.run_episode_remote(
        cl,
        env,
        v,
        0,
        7,
        unit,
        None,
        False,
        scripted_probe(script),
        None,
        None,
        sched,  # type: ignore[arg-type]
    )
    return cl, res


SCHED = InstructionSchedule(first="A sentence", then="B sentence", object="wine_bottle_1")


def held(a: int, b: int, name: str = "wine_bottle_1") -> dict[int, str]:
    return dict.fromkeys(range(a, b), name)


def test_no_schedule_is_current_behaviour() -> None:
    cl, res = run(None, held(12, 40))
    assert [k for k, _ in cl.calls] == list(range(MAX_STEPS // N))
    assert {s for _, s in cl.calls} == {"put the wine bottle on the stove"}
    np.testing.assert_array_equal(
        res["arrays"]["action"], np.concatenate(cl.chunks)
    )  # every chunk fully used
    assert "instr_switch" not in res and "instr_calls" not in res


def test_switch_fires_once_at_detected_step_and_drops_chunk() -> None:
    cl, res = run(SCHED, held(12, 40))  # held from step index 12 → 5 held steps done after step 17
    sw = res["instr_switch"]
    assert sw["switched"] and sw["switch_step"] == 17 and sw["grasp_start_idx"] == 12
    assert sw["held_at_switch"] == "wine_bottle_1" and sw["call"] == 2 and sw["dropped_actions"] == 3
    prompts = [s for _, s in cl.calls]
    assert prompts[:2] == ["A sentence"] * 2 and set(prompts[2:]) == {"B sentence"}
    assert sum(a != b for a, b in zip(prompts, prompts[1:], strict=False)) == 1  # changes exactly once
    assert [c["t"] for c in res["instr_calls"]] == [0, 10, 17, 27, 37, 47, 57]
    assert [c["instruction"] for c in res["instr_calls"]] == prompts
    act = res["arrays"]["action"]
    np.testing.assert_array_equal(act[:17], np.concatenate([cl.chunks[0], cl.chunks[1][:7]]))
    np.testing.assert_array_equal(act[17:27], cl.chunks[2])  # the new call's chunk right after the switch
    assert cl.reset_instr == "A sentence" and cl.record_meta["instruction_schedule"]["then"] == "B sentence"


def test_other_object_first_and_drop_keep_new_sentence() -> None:
    script = {**held(3, 15, "akita_black_bowl_1"), **held(20, 24), **held(30, 36), **held(36, 38, "")}
    cl, res = run(
        SCHED, script
    )  # bowl held 12 steps (no fire), target 4 steps (no fire), then 6 → fire at 35
    sw = res["instr_switch"]
    assert sw["switch_step"] == 35 and sw["grasp_start_idx"] == 30
    prompts = [s for _, s in cl.calls]
    assert prompts.count("A sentence") == 4 and set(prompts[4:]) == {
        "B sentence"
    }  # kept after the drop at 36


def test_target_held_with_another_object_counts() -> None:
    _, res = run(SCHED, held(5, 10, "akita_black_bowl_1|wine_bottle_1"))
    assert res["instr_switch"]["switch_step"] == 10
    assert res["instr_switch"]["held_at_switch"] == "akita_black_bowl_1|wine_bottle_1"


def test_never_grasped_no_switch() -> None:
    cl, res = run(SCHED, held(5, 9))
    assert res["instr_switch"] == {"switched": False, "switch_step": None, "grasp_start_idx": None,
                                   "held_at_switch": None, "call": None, "dropped_actions": 0}  # fmt: skip
    assert {s for _, s in cl.calls} == {"A sentence"}


def test_offline_twin_matches_online() -> None:
    g = [""] * 12 + ["wine_bottle_1"] * 3 + [""] + ["wine_bottle_1"] * 8
    assert first_hold(g, "wine_bottle_1") == 21
    sw = GraspSwitch(SCHED)
    fired = [t + 1 for t, x in enumerate(g) if sw.update(x, t + 1)]
    assert fired == [21]


def test_schedule_validation() -> None:
    d = {"first": "a", "then": "b", "on": "grasp", "object": "bowl"}
    assert InstructionSchedule.from_dict(d).hold_steps == 5
    for bad in (
        {**d, "on": "release"},
        {**d, "extra": 1},
        {"first": "a", "object": "x"},
        {**d, "hold_steps": 0},
    ):
        with pytest.raises(ValueError):
            InstructionSchedule.from_dict(bad)
