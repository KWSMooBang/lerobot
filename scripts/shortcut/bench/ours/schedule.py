"""Mid-episode instruction switch for the `ours` benchmark (T043, opt-in battery field `instruction_schedule`).

    instruction_schedule: {first: <text>, then: <text>, on: grasp, object: <scene object>, hold_steps: 5}

The episode starts with `first`. After every env step the worker feeds the step's grasp string (run_eval
ContactProbe: objects touched by both finger pads, '|'-joined, = steps file `grasped`) to `GraspSwitch.update`.
When `object` has been in it for `hold_steps` consecutive steps (the judge's "same object held ≥ 5 steps",
cand31 _raw/scripts/judge.py MIN_GRASP), the switch fires once: the worker drops the rest of the current
action chunk and calls the policy at once with `then`, which stays to the end of the episode (also if the
object is dropped). Another object held first does not fire it; if `object` is never held the episode
keeps `first` throughout (recorded as switched: false).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

SCHEDULE_KEYS = {"first", "then", "on", "object", "hold_steps"}
DEFAULT_HOLD_STEPS = 5


@dataclass(frozen=True)
class InstructionSchedule:
    first: str
    then: str
    object: str
    on: str = "grasp"
    hold_steps: int = DEFAULT_HOLD_STEPS

    @classmethod
    def from_dict(cls, d: Any) -> InstructionSchedule:
        if not isinstance(d, dict):
            raise ValueError(f"instruction_schedule must be a mapping, got {type(d).__name__}")
        extra = set(d) - SCHEDULE_KEYS
        if extra:
            raise ValueError(
                f"instruction_schedule: unknown keys {sorted(extra)} (allowed {sorted(SCHEDULE_KEYS)})"
            )
        missing = [k for k in ("first", "then", "object") if not d.get(k)]
        if missing:
            raise ValueError(f"instruction_schedule: missing {missing}")
        on = d.get("on", "grasp")
        if on != "grasp":
            raise ValueError(f"instruction_schedule.on: only 'grasp' is supported, got {on!r}")
        n = int(d.get("hold_steps", DEFAULT_HOLD_STEPS))
        if n < 1:
            raise ValueError("instruction_schedule.hold_steps must be ≥ 1")
        return cls(first=str(d["first"]), then=str(d["then"]), object=str(d["object"]), on=on, hold_steps=n)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GraspSwitch:
    """Online 'target held' detector. update(grasped, t) after each env step (t = env steps done so far);
    returns True exactly once, on the step the target has been held for hold_steps consecutive steps."""

    def __init__(self, sched: InstructionSchedule):
        self.sched = sched
        self.run = 0  # consecutive steps with the target held
        self.fired = False
        self.switch_step: int | None = None  # env steps done when the switch fired (= t of the next call)
        self.grasp_start_step: int | None = None  # 0-based index (steps file) of the first held step
        self.held_at_switch: str | None = None  # the full grasp string at the switch step
        self.first_other: str | None = None  # first other object held ≥ hold_steps before the switch

    @staticmethod
    def held(grasped: str) -> list[str]:
        return [g for g in str(grasped).split("|") if g]

    def update(self, grasped: str, t: int) -> bool:
        if self.fired:
            return False
        held = self.held(grasped)
        self.run = self.run + 1 if self.sched.object in held else 0
        if self.run >= self.sched.hold_steps:
            self.fired = True
            self.switch_step = t
            self.grasp_start_step = t - self.sched.hold_steps
            self.held_at_switch = str(grasped)
            return True
        return False

    def info(self) -> dict[str, Any]:
        return {
            "switched": self.fired,
            "switch_step": self.switch_step,
            "grasp_start_idx": self.grasp_start_step,
            "held_at_switch": self.held_at_switch,
        }


def first_hold(grasped: Any, obj: str, hold_steps: int = DEFAULT_HOLD_STEPS) -> int | None:
    """Offline twin of GraspSwitch over a whole steps-file `grasped` array: env steps done when it would
    fire (None if never)."""
    sw = GraspSwitch(InstructionSchedule(first="-", then="-", object=obj, hold_steps=hold_steps))
    for i, g in enumerate(grasped):
        if sw.update(str(g), i + 1):
            return sw.switch_step
    return None
