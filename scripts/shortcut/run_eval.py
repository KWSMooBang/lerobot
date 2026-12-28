"""LIBERO shortcut-observation eval: same env and init states, only the instruction string changes.

    uv run python scripts/shortcut/run_eval.py --policy pi05 --suite libero_goal --condition C4 \
        --instr-set scripts/shortcut/instructions/libero_goal.json --tasks 0-9 --episodes 50 \
        --repeat-idx 0 --seed 7 --out $RUN_DIR --video first:5
    # base π0.5 (not LIBERO-trained) with LIBERO config/processors from the finetune:
    ... --checkpoint lerobot/pi05_base   (→ --libero-adapter auto, --video all)
    # batched: N LIBERO envs in subprocesses, one policy call per chunk for all of them (exec_mode batched-N)
    ... --num-envs 8

Conditions (design doc §4): C0 original · C1 "" · C2 random tokens of the same length · C3 paraphrases ·
C4 object swap · C5 target swap · C6 another task's original sentence (same suite).
C0–C3 stop when the original goal holds (as lerobot-eval). C4–C6 run to the suite's max_steps and check
the original goal and the new goal (`goal_bddl`, predicates only; the scene is still the original BDDL)
every step.

Outputs under --out:
  run_meta.json                     args, inference settings, checkpoint training mix, versions
  episodes.jsonl                    one line per episode (appended; reruns skip finished episodes)
  steps/<suite>/taskNN/<cond>_<variant>[_rK]_initNN.npz    per-step log
  videos/<same path>.mp4            agentview | wrist, 10 fps, overlay (condition, instruction, success)

--num-envs 1 (default) is the single-env path of T001. --num-envs N > 1 runs the same episodes through
parallel/run_multi.py on this GPU (one worker); see parallel/README.md. --backend mock is a CPU-only fake
env + policy for the tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess  # nosec B404
import sys
import textwrap
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import torch  # noqa: E402
from common import (  # noqa: E402
    CONDITIONS,
    DUAL_GOAL_CONDITIONS,
    POLICY_CKPT,
    SUITE_SHORT,
    Variant,
    check_resume,
    checkpoint_training_info,
    ensure_libero_config,
    episode_seed,
    exec_identity,
    libero_env_tag,
    load_instruction_set,
    load_policy,
    model_tag,
    needs_libero_adapter,
    parse_range,
    variants_for,
    video_relpath,
)

from lerobot.envs.utils import preprocess_observation  # noqa: E402
from lerobot.processor.relative_action_processor import bind_relative_anchor  # noqa: E402
from lerobot.utils.constants import ACTION  # noqa: E402

VIDEO_FPS = 10
CONTROL_HZ = 20
FRAME_SIDE = 256
DESCENT_DROP_M = 0.05  # first descent = eef z dropped this far below its start, then bottomed out
BACKENDS = ("libero", "mock")
TIMING_FIELDS = ("time_policy_s", "time_env_s", "wall_time_s")  # differ between reruns of one episode
CUSTOM = "custom"  # user-designed variants (scripts/shortcut/variants, T020): own BDDL + init states


def runs_to_max_steps(condition: str) -> bool:
    """C4–C6 and custom variants run to max_steps and track more than the original goal."""
    return condition in DUAL_GOAL_CONDITIONS or condition == CUSTOM


@cache
def libero() -> SimpleNamespace:
    """LIBERO imports, deferred so the mock backend (CPU tests) runs without LIBERO assets."""
    ensure_libero_config()
    from libero.libero import get_libero_path
    from libero.libero.envs.bddl_utils import robosuite_parse_problem

    from lerobot.envs.libero import TASK_SUITE_MAX_STEPS, LiberoEnv, _get_suite

    return SimpleNamespace(
        get_libero_path=get_libero_path,
        robosuite_parse_problem=robosuite_parse_problem,
        TASK_SUITE_MAX_STEPS=TASK_SUITE_MAX_STEPS,
        LiberoEnv=LiberoEnv,
        get_suite=_get_suite,
    )


# ---------------------------------------------------------------- sim probes


def inner(env: Any) -> Any:
    assert env._env is not None, "reset() the env first"
    return env._env.env  # robosuite/LIBERO problem env


class GoalChecker:
    """Evaluate the :goal of a BDDL file against the running scene (conjunction, like _check_success)."""

    def __init__(self, bddl_path: str):
        self.path = bddl_path
        self.goal_state = libero().robosuite_parse_problem(bddl_path)["goal_state"]

    def missing_objects(self, env: Any) -> list[str]:
        states = inner(env).object_states_dict
        return sorted({name for s in self.goal_state for name in s[1:] if name not in states})

    def __call__(self, env: Any) -> bool:
        e = inner(env)
        return all(e._eval_predicate(s) for s in self.goal_state)


class ContactProbe:
    """Which scene objects/fixtures the gripper touches; 'grasped' = touched by both fingers."""

    def __init__(self, env: Any):
        e = inner(env)
        m = e.sim.model
        roots = {}
        for name, obj in {**e.objects_dict, **e.fixtures_dict}.items():
            roots[m.body_name2id(obj.root_body)] = name
        self.geom_obj: dict[int, str] = {}
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            while b > 0 and b not in roots:
                b = int(m.body_parentid[b])
            if b in roots:
                self.geom_obj[g] = roots[b]
        grip = e.robots[0].gripper
        ids = lambda names: {m.geom_name2id(n) for n in names}  # noqa: E731
        self.grip_geoms = ids(grip.contact_geoms)
        self.left = ids(grip.important_geoms["left_finger"])
        self.right = ids(grip.important_geoms["right_finger"])
        self.sim = e.sim
        self.grip_site = m.site_name2id(grip.important_sites["grip_site"])  # T107: first-close labeller
        self.obj_geoms = np.array(sorted(self.geom_obj), dtype=int)

    def nearest(self) -> tuple[str | None, str | None]:
        """T107: (object / fixture, body) owning the geom whose centre is nearest the gripper site — PSG reach-2's
        first-close labeller, as the libero_pro worker's ContactProbe.nearest (every geom counts, no distance limit)."""
        if not len(self.obj_geoms):
            return None, None
        d = self.sim.data
        dist = np.linalg.norm(d.geom_xpos[self.obj_geoms] - d.site_xpos[self.grip_site], axis=1)
        g = int(self.obj_geoms[int(np.argmin(dist))])
        return self.geom_obj[g], self.sim.model.body_id2name(int(self.sim.model.geom_bodyid[g]))

    def __call__(self) -> tuple[list[str], list[str]]:
        d = self.sim.data
        touched: set[str] = set()
        left: set[str] = set()
        right: set[str] = set()
        for i in range(d.ncon):
            c = d.contact[i]
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if a in self.grip_geoms and b in self.geom_obj:
                    obj = self.geom_obj[b]
                    touched.add(obj)
                    if a in self.left:
                        left.add(obj)
                    if a in self.right:
                        right.add(obj)
        return sorted(touched), sorted(left & right)


def scene_groups(suite: Any) -> dict[int, int]:
    """k = number of tasks in the suite that share this task's scene (same objects, fixtures and
    initial regions). Chance level for SR_new under a language-blind policy is 1/k."""
    lib = libero()
    keys = {}
    for i, t in enumerate(suite.tasks):
        p = lib.robosuite_parse_problem(
            str(Path(lib.get_libero_path("bddl_files")) / t.problem_folder / t.bddl_file)
        )
        regions = {
            name: (r.get("target"), json.dumps(r.get("ranges"), sort_keys=True))
            for name, r in p["regions"].items()
        }
        keys[i] = json.dumps(
            [
                sorted(p["fixtures"].items()),
                sorted(p["objects"].items()),
                sorted(regions.items()),
                p["initial_state"],
            ],
            sort_keys=True,
            default=str,
        )
    return {i: sum(k == keys[i] for k in keys.values()) for i in keys}


def first_descent(eef: np.ndarray, grip_cmd: np.ndarray) -> tuple[int | None, list[float] | None]:
    """xy where the gripper first comes down: z drops DESCENT_DROP_M below start, then the step where it
    stops descending (local min) or a close command arrives, whichever is first."""
    if len(eef) == 0:
        return None, None
    z = eef[:, 2]
    below = np.nonzero(z <= z[0] - DESCENT_DROP_M)[0]
    if len(below) == 0:
        return None, None
    t = int(below[0])
    while t + 1 < len(z) and z[t + 1] < z[t] - 1e-4 and grip_cmd[t] <= 0:
        t += 1
    return t, [float(eef[t, 0]), float(eef[t, 1])]


# ---------------------------------------------------------------- video


def overlay(frame: np.ndarray, lines: list[tuple[str, tuple[int, int, int]]]) -> np.ndarray:
    h = 14
    box_h = 6 + h * len(lines)
    roi = frame[:box_h]
    roi[:] = (roi * 0.45).astype(np.uint8)
    for i, (txt, color) in enumerate(lines):
        cv2.putText(frame, txt, (5, 13 + i * h), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    return frame


def compose_frame(obs: dict, header: list[tuple[str, tuple[int, int, int]]]) -> np.ndarray:
    views = []
    for key in ("image", "image2"):
        img = np.ascontiguousarray(obs["pixels"][key][::-1, ::-1])  # policy view (180° rotation)
        views.append(cv2.resize(img, (FRAME_SIDE, FRAME_SIDE), interpolation=cv2.INTER_AREA))
    return overlay(np.concatenate(views, axis=1), header)


def header_lines(
    v: Variant, init_idx: int, t: int, t_orig: int | None, t_new: int | None, dual: bool, tag: str = ""
) -> list[tuple[str, tuple[int, int, int]]]:
    white, green, red, grey = (255, 255, 255), (80, 255, 80), (255, 90, 90), (200, 200, 200)
    instr = v.instruction if v.instruction else '""'
    wrapped = textwrap.wrap(instr, 62)[:2] or ['""']
    lines = [(f"{tag}  {v.condition} {v.variant}  init {init_idx:02d}  t={t}".strip(), white)]
    lines += [(f"> {w}" if i == 0 else f"  {w}", grey) for i, w in enumerate(wrapped)]
    ok = lambda tt: (f"yes@{tt}", green) if tt is not None else ("no", red)  # noqa: E731
    s, c = ok(t_orig)
    if dual:
        s2, c2 = ok(t_new)
        lines += [(f"orig goal: {s}", c), (f"new goal:  {s2}", c2)]
    else:
        lines.append((f"success: {s}", c))
    return lines


# ---------------------------------------------------------------- rollout


def _batchify(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _batchify(v) for k, v in x.items()}
    return np.asarray(x)[None]


class EpisodeStepper:
    """Env side of one episode: reset() → obs, then step(action) until it returns True, then result().

    Shared by the single-env loop (run_episode) and the batched env subprocesses (parallel/envproc.py),
    so both log, stop and score episodes the same way. C0–C3 stop at the original goal; C4–C6 run to
    max_steps and track both goals.

    Custom variants (T020) also pass `orig_goal` (the base task goal, checked instead of the env's own
    success, which is the variant goal) and `track` ({name: goal}): the first step each tracked goal holds
    goes to goals_reached, goals true right after reset to goals_initial. Without them nothing changes."""

    def __init__(
        self,
        env: Any,
        v: Variant,
        init_idx: int,
        ep_seed: int,
        max_steps: int,
        new_goal: Callable[[Any], bool] | None,
        record_video: bool,
        tag: str = "",
        probe_cls: Callable[[Any], Callable[[], tuple[list[str], list[str]]]] = ContactProbe,
        orig_goal: Callable[[Any], bool] | None = None,
        track: dict[str, Callable[[Any], bool]] | None = None,
    ):
        self.env, self.v, self.init_idx, self.ep_seed = env, v, init_idx, ep_seed
        self.max_steps, self.new_goal, self.record_video, self.tag = max_steps, new_goal, record_video, tag
        self.probe_cls = probe_cls
        self.dual = runs_to_max_steps(v.condition)
        self.orig_goal, self.track = orig_goal, track

    def reset(self) -> dict:
        np.random.seed(self.ep_seed % 2**32)
        self.env.init_state_id = self.init_idx
        self.obs, _ = self.env.reset(seed=self.ep_seed)
        self.probe = self.probe_cls(self.env)
        self.t_orig: int | None = None
        self.t_new: int | None = None
        self.frames: list[np.ndarray] = []
        if self.record_video:
            self.frames.append(self._frame(0))
        self.log: dict[str, list] = {
            k: [] for k in ("eef_pos", "eef_quat", "gripper_qpos", "action", "goal_orig", "goal_new")
        }
        self.contacts: list[str] = []
        self.grasped: list[str] = []
        self.prev_cmd = -1.0  # T107: the gripper starts open
        self.first_close: tuple | None = None  # T107: (t, object, body), PSG reach-2 first close
        self.t_env = 0.0
        self.t = 0
        self.done = self.max_steps <= 0
        if self.track is not None:
            self.goals_initial = sorted(n for n, g in self.track.items() if g(self.env))
            self.goals_reached: dict[str, int | None] = dict.fromkeys(self.track)
            self.track_log: list[list[bool]] = []
        return self.obs

    def _frame(self, t: int) -> np.ndarray:
        return compose_frame(
            self.obs, header_lines(self.v, self.init_idx, t, self.t_orig, self.t_new, self.dual, self.tag)
        )

    def step(self, a: np.ndarray) -> bool:
        assert not self.done, "episode already finished"
        toc = time.perf_counter()
        self.obs, _, _, _, info = self.env.step(a)
        self.t_env += time.perf_counter() - toc
        t = self.t
        g_orig = bool(info["is_success"]) if self.orig_goal is None else bool(self.orig_goal(self.env))
        g_new = bool(self.new_goal(self.env)) if self.new_goal is not None else False
        if self.track is not None:
            row = [bool(g(self.env)) for g in self.track.values()]
            for name, hit in zip(self.track, row, strict=True):
                if hit and self.goals_reached[name] is None:
                    self.goals_reached[name] = t + 1
            self.track_log.append(row)
        if g_orig and self.t_orig is None:
            self.t_orig = t + 1
        if g_new and self.t_new is None:
            self.t_new = t + 1
        touched, grasp = self.probe()
        if self.first_close is None and float(a[6]) > 0 >= self.prev_cmd and hasattr(self.probe, "nearest"):
            self.first_close = (t + 1, *self.probe.nearest())  # T107 (libero_pro worker: after the step, 1-based t)
        self.prev_cmd = float(a[6])
        rs = self.obs["robot_state"]
        self.log["eef_pos"].append(rs["eef"]["pos"])
        self.log["eef_quat"].append(rs["eef"]["quat"])
        self.log["gripper_qpos"].append(rs["gripper"]["qpos"])
        self.log["action"].append(a)
        self.log["goal_orig"].append(g_orig)
        self.log["goal_new"].append(g_new)
        self.contacts.append("|".join(touched))
        self.grasped.append("|".join(grasp))
        if self.record_video and (t + 1) % (CONTROL_HZ // VIDEO_FPS) == 0:
            self.frames.append(self._frame(t + 1))
        self.t = t + 1
        self.done = (not self.dual and g_orig) or self.t >= self.max_steps
        return self.done

    def result(self, time_policy_s: float) -> dict[str, Any]:
        dual, contacts, grasped, frames = self.dual, self.contacts, self.grasped, self.frames
        t_orig, t_new = self.t_orig, self.t_new
        if self.record_video:  # hold the last frame ~1 s with the final verdict
            last = self._frame(len(contacts))
            frames.extend([last] * VIDEO_FPS)

        arr = {
            k: np.asarray(x, dtype=np.float32 if k not in ("goal_orig", "goal_new") else bool)
            for k, x in self.log.items()
        }
        arr["gripper_cmd"] = arr["action"][:, 6] if len(arr["action"]) else np.zeros(0, np.float32)
        arr["gripper_closing"] = arr["gripper_cmd"] > 0
        arr["gripper_width"] = (
            arr["gripper_qpos"][:, 0] - arr["gripper_qpos"][:, 1] if len(arr["gripper_qpos"]) else np.zeros(0)
        )
        arr["contacts"] = np.asarray(contacts, dtype=str)
        arr["grasped"] = np.asarray(grasped, dtype=str)
        extra: dict[str, Any] = {}
        if self.track is not None:
            names = list(self.track)
            arr["goal_track"] = np.asarray(self.track_log, dtype=bool).reshape(
                len(self.track_log), len(names)
            )
            arr["goal_track_names"] = np.asarray(names, dtype=str)
            extra = {
                "goals_reached": dict(self.goals_reached),
                "goals_final": {
                    n: bool(self.track_log[-1][i]) if self.track_log else False for i, n in enumerate(names)
                },
                "goals_initial": self.goals_initial,
            }

        first_grasp = first_grasp_t = None
        for t, (g, closing) in enumerate(zip(grasped, arr["gripper_closing"], strict=True)):
            if g and closing:
                first_grasp, first_grasp_t = g.split("|")[0], t + 1
                break
        first_contact = next((c.split("|")[0] for c in contacts if c), None)
        descent_t, descent_xy = first_descent(arr["eef_pos"], arr["gripper_cmd"])
        return {
            "arrays": arr,
            "frames": frames,
            "success_orig": t_orig is not None,
            "success_new": (t_new is not None) if dual else None,
            "t_orig": t_orig,
            "t_new": t_new if dual else None,
            "first_grasp_object": first_grasp,
            "first_grasp_t": first_grasp_t,
            "first_contact_object": first_contact,
            "first_close_t": self.first_close[0] if self.first_close else None,  # T107
            "first_close_object": self.first_close[1] if self.first_close else None,
            "first_close_body": self.first_close[2] if self.first_close else None,
            "first_descent_xy": descent_xy,
            "first_descent_t": None if descent_t is None else descent_t + 1,
            "n_steps": len(contacts),
            "time_policy_s": round(time_policy_s, 2),
            "time_env_s": round(self.t_env, 2),
            "final_success_orig": bool(arr["goal_orig"][-1]) if len(contacts) else False,
            "final_success_new": (bool(arr["goal_new"][-1]) if len(contacts) else False) if dual else None,
            **extra,
        }


_TWIN: dict[str, Any] = {}  # T105 visual route (SC_TWIN): {"env": twin LiberoEnv, "swap": [[x, y]], "cams": [...]}
# T106 position prior (SC_TWIN "move": [[obj, dx, dy]]): the twin draws one object's body subtree shifted in xy
_MOVE: dict[str, Any] = {}  # T106 position prior (SC_MOVE): {"obj": name, "dxy": [dx, dy]} — a physics move


def move_init_state(env: Any, init_idx: int) -> None:
    """T106 (SC_MOVE): the episode starts from init state init_idx with one object's free-joint xy shifted by dxy,
    before LIBERO's settle steps (the move is in the simulated state, so the robot meets the object there).
    The env's init-state table is restored from the original copy first, so only this episode's row is moved."""
    env._ensure_env()
    model = env._env.sim.model
    if "orig" not in _MOVE:
        _MOVE["orig"] = np.array(env._init_states, copy=True)
        names = sorted({n for rows in _MOVE.get("place_by_init", {"": _MOVE.get("place", [])}).values() for n, _, _ in rows}
                       ) if "place" in _MOVE else [_MOVE["obj"]]
        _MOVE["qadrs"] = {}
        for n in names:
            qadr, qend = model.get_joint_qpos_addr(f"{n}_joint0")
            assert qend - qadr == 7, f"{n}_joint0 is not a free joint"
            _MOVE["qadrs"][n] = int(qadr)
        if "obj" in _MOVE:
            _MOVE["qadr"] = _MOVE["qadrs"][_MOVE["obj"]]
    states = np.array(_MOVE["orig"], copy=True)
    row = init_idx % len(states)
    assert states.shape[1] == 1 + model.nq + model.nv, (states.shape, model.nq, model.nv)
    if "place" in _MOVE:  # T107: {"place": [[obj, x, y], ...]} — absolute xy (z and orientation of the row kept)
        for n, x, y in _MOVE["place"]:
            q = _MOVE["qadrs"][n]
            states[row, 1 + q:1 + q + 2] = np.asarray([x, y], dtype=states.dtype)
    else:
        states[row, 1 + _MOVE["qadr"]:1 + _MOVE["qadr"] + 2] += np.asarray(_MOVE["dxy"], dtype=states.dtype)
    env._init_states = states


def move_record(env: Any, init_idx: int) -> dict[str, Any]:
    """Where the moved object and every other object sit after the settle steps (world xyz), and the intended
    xy (the init state's xy + dxy), for the episode record."""
    e = inner(env)
    pos = {n: [round(float(v), 5) for v in e.sim.data.body_xpos[e.obj_body_id[n]]] for n in e.objects_dict}
    if "place" in _MOVE:  # T107
        return {"place": _MOVE["place"], "objects_after_settle": pos}
    qadr = _MOVE["qadr"]
    row = _MOVE["orig"][init_idx % len(_MOVE["orig"])]
    xy0 = [float(row[1 + qadr]), float(row[2 + qadr])]
    return {"obj": _MOVE["obj"], "dxy": list(_MOVE["dxy"]), "xy_clean": xy0,
            "xy_target": [xy0[0] + _MOVE["dxy"][0], xy0[1] + _MOVE["dxy"][1]], "objects_after_settle": pos}


# what the renderer reads (mjv_updateScene): geoms / bodies / sites / cameras / lights in world coordinates
TWIN_KIN = ("xpos", "xquat", "xmat", "geom_xpos", "geom_xmat", "site_xpos", "site_xmat", "cam_xpos", "cam_xmat",
            "light_xpos", "light_xdir")


def install_render_capture(env: Any) -> None:
    """Record the real env's state and world kinematics at the moment its agentview camera renders. robosuite
    renders camera observations inside the control step, after a physics substep, and MuJoCo's mj_step leaves the
    world kinematics at the positions *before* that substep's integration — so the rendered robot is one substep
    behind the state's qpos, and recomputing the kinematics from qpos (mj_forward) draws a slightly different
    picture. The twin therefore renders from the captured kinematics themselves. Survives LIBERO's hard resets
    (which swap the sensors through modify_observable). Read-only for the real env."""
    env._ensure_env()
    rs = env._env.env
    if getattr(rs, "_t105_capture", False):
        return

    def wrap(sensor: Any) -> Any:
        def cap(obs_cache: Any) -> Any:
            d = rs.sim.data
            _TWIN["state"] = rs.sim.get_state().flatten()
            _TWIN["kin"] = {k: np.array(getattr(d, k)) for k in TWIN_KIN}
            return sensor(obs_cache)

        cap.__modality__ = sensor.__modality__
        return cap

    ob = rs._observables["agentview_image"]
    ob.set_sensor(wrap(ob._sensor))
    orig_modify = rs.modify_observable

    def modify(observable_name: str, attribute: str, modifier: Any) -> Any:
        if observable_name == "agentview_image" and attribute == "sensor":
            modifier = wrap(modifier)
        return orig_modify(observable_name, attribute, modifier)

    rs.modify_observable = modify
    rs._t105_capture = True


def twin_images(env: Any, policy: Any, pre: Any, env_pre: Any, instruction: str, obs: Any = None) -> dict[int, Any]:
    """The twin env takes the real env's whole MuJoCo state, then the xy positions of each swapped object pair are
    exchanged (heights and orientations kept) and the scene is rendered; its images go through the same
    observation → policy-input path as the real ones. The real env is never touched. {camera index: image}."""
    obs_t = twin_render(obs)[0]
    batch = preprocess_observation(_batchify(obs_t))
    batch["task"] = [instruction]
    batch = pre(env_pre(batch))
    images, _ = policy._preprocess_images(batch)
    return {int(c[3:]) - 1: images[int(c[3:]) - 1].detach() for c in _TWIN["cams"]}


def twin_render(obs: Any = None, seg_cams: tuple[str, ...] = (), seg_hw: tuple[int, int] = (256, 256)
                ) -> tuple[dict, dict[str, np.ndarray]]:
    """The twin's formatted observation (twin_images' first half), plus T106 segmentation renders
    {MuJoCo camera name: (H, W, 2) [objtype, objid]} of the same drawn kinematics."""
    twin = _TWIN["env"]
    twin._ensure_env()
    ts = twin._env.sim
    ts.set_state_from_flattened(_TWIN["state"])  # the real state when the real cameras rendered this observation
    ts.forward()
    td, tm, kin = ts.data, ts.model, _TWIN["kin"]
    for k in TWIN_KIN:  # draw exactly what the real camera drew ...
        getattr(td, k)[:] = kin[k]
    for x, y in _TWIN.get("swap", []):  # ... except the two objects, whose xy positions are exchanged (z, rotation kept)
        rx = tm.body_rootid[tm.jnt_bodyid[tm.joint_name2id(f"{x}_joint0")]]
        ry = tm.body_rootid[tm.jnt_bodyid[tm.joint_name2id(f"{y}_joint0")]]
        delta = kin["xpos"][ry, :2] - kin["xpos"][rx, :2]
        for root, dl in ((rx, delta), (ry, -delta)):
            b = np.where(tm.body_rootid == root)[0]
            td.xpos[b, :2] += dl
            td.geom_xpos[np.isin(tm.geom_bodyid, b), :2] += dl
            td.site_xpos[np.isin(tm.site_bodyid, b), :2] += dl
    for name, dx, dy in _TWIN.get("move", []):  # T106: one object drawn shifted by (dx, dy) (z, rotation kept)
        root = tm.body_rootid[tm.jnt_bodyid[tm.joint_name2id(f"{name}_joint0")]]
        b = np.where(tm.body_rootid == root)[0]
        dl = np.array([dx, dy])
        td.xpos[b, :2] += dl
        td.geom_xpos[np.isin(tm.geom_bodyid, b), :2] += dl
        td.site_xpos[np.isin(tm.site_bodyid, b), :2] += dl
    for name, x, y in _TWIN.get("place", []):  # T107: drawn with its root body at world xy (z, rotation kept)
        root = tm.body_rootid[tm.jnt_bodyid[tm.joint_name2id(f"{name}_joint0")]]
        b = np.where(tm.body_rootid == root)[0]
        dl = np.array([x, y]) - kin["xpos"][root, :2]
        td.xpos[b, :2] += dl
        td.geom_xpos[np.isin(tm.geom_bodyid, b), :2] += dl
        td.site_xpos[np.isin(tm.site_bodyid, b), :2] += dl
    obs_t = twin._format_raw_obs(twin._env.env._get_observations(force_update=True))
    dump = os.environ.get("SC_TWIN_DUMP")
    if dump and _TWIN.setdefault("n_dump", 0) < 3:
        if obs is not None:  # debug: the twin's formatted images against the real observation's
            for k, im in obs["pixels"].items():
                dd = np.abs(im.astype(int) - obs_t["pixels"][k].astype(int))
                print(f"[twin] call {_TWIN['n_dump']} {k}: max|Δpixel| {int(dd.max())}, {int((dd > 0).sum())} values",
                      flush=True)
                Path(dump).mkdir(parents=True, exist_ok=True)
                imageio.imwrite(Path(dump) / f"real_vs_twin_{_TWIN['n_dump']}_{k}.png",
                                np.concatenate([im, obs_t["pixels"][k]], 1)[::-1, ::-1])
        _TWIN["n_dump"] += 1
    segs = {c: seg_render(ts, c, seg_hw) for c in seg_cams}
    return obs_t, segs


def _subtree_geoms(sim: Any, obj: str) -> np.ndarray:
    """T107: geom ids of the body subtree that carries the object's free joint."""
    m = sim.model
    root = m.body_rootid[m.jnt_bodyid[m.joint_name2id(f"{obj}_joint0")]]
    return np.where(np.isin(np.asarray(m.geom_bodyid), np.where(np.asarray(m.body_rootid) == root)[0]))[0]


def seg_render(sim: Any, camera: str, hw: tuple[int, int] = (256, 256)) -> np.ndarray:
    """(H, W, 2) [objtype, objid] segmentation of what `sim`'s kinematics draw from `camera` (T106). robosuite's own
    read_pixels(segmentation=True) overflows uint8 under numpy 2, so the id colours are decoded here the same way."""
    from robosuite.utils.binding_utils import _MjSim_render_lock

    ctx = sim._render_context_offscreen
    with _MjSim_render_lock:
        ctx.render(width=hw[1], height=hw[0], camera_id=sim.model.camera_name2id(camera), segmentation=True)
        rgb = ctx.read_pixels(hw[1], hw[0], depth=False, segmentation=False)
        ngeom = ctx.scn.ngeom
        table = np.full((ngeom + 1, 2), -1, dtype=np.int32)
        for i in range(ngeom):
            g = ctx.scn.geoms[i]
            if g.segid != -1:
                table[g.segid + 1] = (g.objtype, g.objid)
    ids = rgb[..., 0].astype(np.int64) + rgb[..., 1].astype(np.int64) * 256 + rgb[..., 2].astype(np.int64) * 65536
    ids[ids >= ngeom + 1] = 0
    return table[ids]


TOK_CAM = {"robot0_eye_in_hand": ("wrist", "image2"), "agentview": ("agentview", "image")}
TOK_GRID = 16  # SigLIP 224 px / patch 14: 16 × 16 tokens per camera, row-major


def token_coverage(sim: Any, obs: dict, vis_cfg: dict, vgeoms: dict, check: bool = False) -> dict[str, list]:
    """T108: {"target@wrist": 256 floats, ...}: the fraction of each image token's patch covered by the object
    (vis_cfg objs[0] = target, objs[1] = partner), on the image the policy reads: the camera's raw render at the
    observation size, rotated 180° as the LIBERO env processor does (flip H and W), cut into 16 × 16 patches
    (the policy's resize to 224 maps a 256² image's 16-px blocks onto its 14-px patches). With check: the camera's RGB
    render at that size must equal the observation's raw pixels (same orientation), else stop."""
    out: dict[str, list] = {}
    for c in vis_cfg["cams"]:
        cam, key = TOK_CAM[c]
        raw = np.asarray(obs["pixels"][key])
        h, w = raw.shape[:2]
        assert h % TOK_GRID == 0 and w % TOK_GRID == 0, raw.shape
        if check:
            from robosuite.utils.binding_utils import _MjSim_render_lock

            ctx = sim._render_context_offscreen
            with _MjSim_render_lock:
                ctx.render(width=w, height=h, camera_id=sim.model.camera_name2id(c), segmentation=False)
                rgb = ctx.read_pixels(w, h, depth=False, segmentation=False)
            d_same = float(np.abs(rgb.astype(np.int16) - raw.astype(np.int16)).mean())
            d_flip = float(np.abs(rgb[::-1, ::-1].astype(np.int16) - raw.astype(np.int16)).mean())
            print(f"[tok-check] {c} {h}x{w} |render - obs| same {d_same:.3f} rot180 {d_flip:.3f}", flush=True)
            assert d_same < 1.0 < d_flip, f"segmentation orientation check failed: {d_same} {d_flip}"
        seg = seg_render(sim, c, (h, w))[::-1, ::-1]
        for name, o in zip(("target", "partner"), vis_cfg["objs"]):
            m = ((seg[..., 0] == 5) & np.isin(seg[..., 1], vgeoms[o])).astype(np.float32)
            out[f"{name}@{cam}"] = m.reshape(TOK_GRID, h // TOK_GRID, TOK_GRID, w // TOK_GRID).mean((1, 3)).ravel().tolist()
    return out


def run_episode(
    env: Any,
    policy: Any,
    pre: Any,
    post: Any,
    env_pre: Any,
    env_post: Any,
    v: Variant,
    init_idx: int,
    ep_seed: int,
    max_steps: int,
    new_goal: Callable[[Any], bool] | None,
    record_video: bool,
    tag: str = "",
    probe_cls: Callable[[Any], Callable[[], tuple[list[str], list[str]]]] = ContactProbe,
    orig_goal: Callable[[Any], bool] | None = None,
    track: dict[str, Callable[[Any], bool]] | None = None,
) -> dict[str, Any]:
    """Single-env episode (exec_mode single). Flow-matching noise comes from the global torch RNG
    seeded with ep_seed; the batched path draws the same stream from a per-episode generator."""
    policy.reset()
    pre.reset()
    post.reset()
    bind_relative_anchor(policy, pre)
    torch.manual_seed(ep_seed)
    ep = EpisodeStepper(
        env, v, init_idx, ep_seed, max_steps, new_goal, record_video, tag, probe_cls, orig_goal, track
    )
    if _TWIN:
        install_render_capture(env)
        if "place_by_init" in _TWIN:  # T107: this episode's twin placements
            _TWIN["place"] = _TWIN["place_by_init"][str(init_idx)]
    if _MOVE and "place_by_init" in _MOVE:  # T107: this episode's physics placements
        _MOVE["place"] = _MOVE["place_by_init"][str(init_idx)]
    if _MOVE:  # T106: this episode's init state with the one object moved (physics)
        move_init_state(env, init_idx)
    obs = ep.reset()
    moved = move_record(env, init_idx) if _MOVE else None
    if _TWIN:  # T105 visual route: rebuild the twin exactly as the real env (LIBERO rebuilds its model on every
        # reset, from the episode's seed), with the global RNG states put back afterwards
        rng = (np.random.get_state(), torch.get_rng_state())
        np.random.seed(ep_seed % 2**32)
        _TWIN["env"].init_state_id = init_idx
        _TWIN["env"].reset(seed=ep_seed)
        np.random.set_state(rng[0])
        torch.set_rng_state(rng[1])
        _TWIN["n_dump"] = 0
    t_policy = 0.0
    done = ep.done
    # SC_WIRE=1 (T085): keep the observation of every policy call as the processor got it (after env_pre),
    # images as uint8 HWC, so an open-loop graph can replay the exact call (graph_a.py --wire)
    wire: dict[str, list] | None = {"image": [], "image2": [], "state": [], "t": []} if os.environ.get(
        "SC_WIRE"
    ) else None
    n_step = 0
    vis_cfg = json.loads(os.environ["SC_VIS"]) if os.environ.get("SC_VIS") else None  # T107 target visibility
    vis: dict[str, list] | None = None
    if vis_cfg is not None:
        vis = {"t": []} | {f"{o}@{c}": [] for o in vis_cfg["objs"] for c in vis_cfg["cams"]}
        vsim = inner(env).sim
        vgeoms = {o: _subtree_geoms(vsim, o) for o in vis_cfg["objs"]}
    if (ph0 := sys.modules.get("patch_hooks")) is not None:
        ph0.CALL_STATE.pop("cos", None)  # T107: per-call cosine log of this episode only
    ah = sys.modules.get("attn_hooks")  # T108: action-expert attention log / mass-match (SC_ATTN)
    while not done:
        tic = time.perf_counter()
        if vis is not None and len(getattr(policy, "_action_queue", ())) == 0:
            vis["t"].append(n_step)
            for c in vis_cfg["cams"]:
                seg = seg_render(vsim, c, tuple(vis_cfg.get("hw", (128, 128))))
                for o in vis_cfg["objs"]:
                    vis[f"{o}@{c}"].append(int(((seg[..., 0] == 5) & np.isin(seg[..., 1], vgeoms[o])).sum()))
        if ah is not None and len(getattr(policy, "_action_queue", ())) == 0:
            tok = {}
            if vis_cfg is not None and vis_cfg.get("tok"):  # T108: per-token object coverage of the policy images
                tok = token_coverage(vsim, obs, vis_cfg, vgeoms, check=n_step == 0)
            ah.CALL_STATE.update(init=init_idx, step=n_step, ever_closed=ep.first_close is not None,
                                 ever_grasped=any(ep.grasped), grasped=bool(ep.grasped and ep.grasped[-1]), tok=tok)
        batch = preprocess_observation(_batchify(obs))
        batch["task"] = [v.instruction]
        batch = env_pre(batch)
        if wire is not None and len(getattr(policy, "_action_queue", ())) == 0:
            for key, name in (("observation.images.image", "image"), ("observation.images.image2", "image2")):
                im = batch[key][0].detach().float().cpu()
                wire[name].append((im * 255).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).numpy())
            wire["state"].append(batch["observation.state"][0].detach().float().cpu().numpy())
            wire["t"].append(n_step)
        if (ph := sys.modules.get("patch_hooks")) is not None and len(getattr(policy, "_action_queue", ())) == 0:
            ph.CALL_STATE.update(step=n_step, grasped=bool(ep.grasped and ep.grasped[-1]),  # T087 patch "when"
                                  init=init_idx,  # T105: per-episode choice of the resample source
                                  ever_grasped=any(ep.grasped),  # T105 visual route: before the first grasp
                                  ever_closed=ep.first_close is not None)  # T107: before the first gripper close
            if _TWIN and (_TWIN.get("always") or not any(ep.grasped) or ep.first_close is None):
                # T105 visual route: the twin scene's images for the source pass (T107: also before the first close,
                # or at every call with "always")
                ph.CALL_STATE.update(src_images=twin_images(env, policy, pre, env_pre, v.instruction, obs),
                                     src_images_step=n_step)
        batch = pre(batch)
        with torch.inference_mode():
            action = policy.select_action(batch)
        action = env_post({ACTION: post(action)})[ACTION]
        a = action.to("cpu").numpy()[0]
        t_policy += time.perf_counter() - tic
        done = ep.step(a)
        obs = ep.obs
        n_step += 1
    res = ep.result(t_policy)
    if moved is not None:
        res["move"] = moved
    if ah is not None:  # T108: this episode's attention log
        ah.end_episode(init_idx, res)
    if vis is not None:  # T107: pixels of each object per camera at every policy call (real env, call start)
        res["arrays"].update({f"vis:{k}": np.asarray(v, dtype=np.int32) for k, v in vis.items()})
    if ph0 is not None and ph0.CALL_STATE.get("cos"):  # T107: kv "log_cos" — (call step, layer, cos) per entry
        for key, rows in ph0.CALL_STATE.pop("cos").items():
            res["arrays"][f"cos:{key}"] = np.asarray(rows, dtype=np.float32)
    if wire is not None:
        res["wire"] = {kk: np.stack(vv) for kk, vv in wire.items()}
    return res


def write_video(path: Path, frames: list[np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(path, frames, fps=VIDEO_FPS, codec="libx264", quality=7, macro_block_size=8)


def tmp_path(path: Path) -> Path:
    """Sibling temp name with the same suffix (imageio picks the format from it)."""
    return path.with_name(f"{path.stem}.tmp-{os.getpid()}-{threading.get_ident()}{path.suffix}")


def save_npz(path: Path, arrays: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp_path(path)
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_episode(out: Path, rel: str, res: dict[str, Any], record_video: bool) -> tuple[str, str | None]:
    """Write steps/<rel>.npz (+ videos/<rel>.mp4); pops arrays and frames from res. Returns both paths
    relative to out. Each file is written to a temp name and os.replace'd, so a writer killed mid-way
    never leaves a truncated file at the final path (an earlier complete copy stays intact)."""
    steps_file = out / "steps" / f"{rel}.npz"
    save_npz(steps_file, res.pop("arrays"))
    frames = res.pop("frames")
    video_file = None
    if record_video:
        video_file = f"videos/{rel}.mp4"
        final = out / video_file
        tmp = tmp_path(final)
        write_video(tmp, frames)
        os.replace(tmp, final)
    return str(steps_file.relative_to(out)), video_file


def episode_record(
    run: dict[str, Any],
    task_id: int,
    v: Variant,
    init_idx: int,
    ep_seed: int,
    res: dict[str, Any],
    steps_file: str,
    video_file: str | None,
    wall_time_s: float,
) -> dict[str, Any]:
    """One episodes.jsonl line. `run` = RunSpec.info() (model tag, checkpoint, suite, originals, scene_k).
    Custom variants also get source_init_idx (the base init the stored state came from; C0 pairing)."""
    extra: dict[str, Any] = {}
    if v.condition == CUSTOM:
        src = v.meta.get("source_init")
        extra["source_init_idx"] = src[init_idx] if src is not None and init_idx < len(src) else None
    return {
        "model": run["tag"],
        "policy": run["policy"],
        "ckpt": run["ckpt"],
        "suite": run["suite"],
        "task_id": task_id,
        "init_idx": init_idx,
        "repeat_idx": run["repeat_idx"],
        "condition": v.condition,
        "variant": v.variant,
        "instruction": v.instruction,
        "original_instruction": run["originals"][str(task_id)],
        **res,
        "goal_bddl": v.goal_bddl,
        "variant_meta": v.meta,
        "scene_k": run["scene_k"][str(task_id)],
        "max_steps": run["max_steps"],
        "early_stop": not runs_to_max_steps(v.condition),
        "seed": ep_seed,
        "video": video_file,
        "steps_file": steps_file,
        "wall_time_s": round(wall_time_s, 2),
        **extra,
    }


def episode_line(rec: dict[str, Any]) -> str:
    return (
        f"[ep] task {rec['task_id']} {rec['condition']}/{rec['variant']} init {rec['init_idx']:02d} "
        f"orig={rec['success_orig']}@{rec['t_orig']} new={rec['success_new']}@{rec['t_new']} "
        f"grasp={rec['first_grasp_object']} steps={rec['n_steps']} {rec['wall_time_s']}s"
    )


# ---------------------------------------------------------------- run planning


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()  # nosec B607
    except Exception:
        return "unknown"


def parse_video(spec: str) -> int | None:
    """'all' -> None (no cap), 'none' -> 0, 'first:N' -> N first init indices per (task, variant)."""
    if spec == "all":
        return None
    if spec == "none":
        return 0
    if spec.startswith("first:"):
        return int(spec.split(":", 1)[1])
    raise ValueError(f"--video must be all|none|first:N, got {spec}")


def gpu_name(device: str) -> str:
    if device.startswith("cuda") and torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "cpu"


@dataclass
class RunSpec:
    """One (checkpoint, suite, condition, repeat) run, resolved from run_eval.py arguments."""

    args: argparse.Namespace
    ckpt: str
    adapter: str | None
    tag: str
    out: Path
    video_cap: int | None
    max_steps: int
    suite: Any
    instr_set: dict[str, Any]
    k_by_task: dict[int, int]
    identity: dict[str, Any]

    def info(self) -> dict[str, Any]:
        """JSON-safe fields the episode records need (keys are str for JSON round trips)."""
        return {
            "tag": self.tag,
            "policy": self.args.policy,
            "ckpt": self.ckpt,
            "adapter": self.adapter,
            "suite": self.args.suite,
            "condition": self.args.condition,
            "repeat_idx": self.args.repeat_idx,
            "max_steps": self.max_steps,
            "n_action_steps": self.args.n_action_steps,
            "originals": {str(i): t["original"] for i, t in self.instr_set["_suite_tasks"].items()},
            "scene_k": {str(i): k for i, k in self.k_by_task.items()},
            "out": str(self.out),
            "identity": self.identity,
            "backend": self.args.backend,
        }

    def done_keys(self) -> set[tuple]:
        """(task, condition, variant, init, repeat) already in episodes.jsonl."""
        done: set[tuple] = set()
        ep_path = self.out / "episodes.jsonl"
        if ep_path.exists():
            for line in ep_path.read_text().splitlines():
                r = json.loads(line)
                done.add((r["task_id"], r["condition"], r["variant"], r["init_idx"], r["repeat_idx"]))
        return done


def suite_tasks(args: argparse.Namespace) -> tuple[Any, dict[int, dict[str, Any]], dict[int, int]]:
    """(suite object, {task: {task_id, original, bddl}}, scene_k by task) for the chosen backend."""
    if args.backend == "mock":
        from mock_backend import mock_suite

        suite = mock_suite(args.suite)
        tasks = {i: dict(t) for i, t in enumerate(suite.task_info)}
        return suite, tasks, {i: len(tasks) for i in tasks}
    lib = libero()
    suite = lib.get_suite(args.suite)
    bddl_root = Path(lib.get_libero_path("bddl_files"))
    tasks = {
        i: {"task_id": i, "original": t.language, "bddl": str(bddl_root / t.problem_folder / t.bddl_file)}
        for i, t in enumerate(suite.tasks)
    }
    return suite, tasks, scene_groups(suite)


def default_max_steps(args: argparse.Namespace) -> int:
    if args.max_steps:
        return int(args.max_steps)
    if args.backend == "mock":
        from mock_backend import MOCK_MAX_STEPS

        return MOCK_MAX_STEPS
    return int(libero().TASK_SUITE_MAX_STEPS[args.suite])


def prepare_run(
    args: argparse.Namespace, exec_mode: str, gpu: str | None, identity_extra: dict[str, Any] | None = None
) -> RunSpec:
    """Resolve checkpoint/adapter/tag/video/max_steps, load the instruction set and suite, build the
    identity (incl. exec_mode, GPU model, torch, CUDA) and check it against an existing --out.
    `identity_extra` is merged last (bench/ours: the policy server's exec fields and `via`)."""
    ckpt = args.checkpoint or POLICY_CKPT[args.policy]
    adapter = args.libero_adapter
    if adapter == "auto":
        adapter = POLICY_CKPT[args.policy] if args.backend != "mock" and needs_libero_adapter(ckpt) else None
    elif adapter == "none":
        adapter = None
    tag = args.model_tag or model_tag(ckpt)
    if args.video is None:  # base checkpoints: qualitative comparison is the point → keep every video
        args.video = "all" if adapter else "first:5"
    out = Path(args.out)
    video_cap = parse_video(args.video)
    max_steps = default_max_steps(args)

    if args.instr_set is None:
        if args.condition != CUSTOM:
            raise SystemExit("--instr-set is required (except for --condition custom)")
        args.instr_set = str(Path(__file__).resolve().parent / "instructions" / f"{args.suite}.json")
    suite, tasks, k_by_task = suite_tasks(args)
    instr_set = load_instruction_set(args.instr_set)
    if instr_set.get("suite") not in (None, args.suite):
        raise ValueError(f"instruction set is for {instr_set['suite']}, not {args.suite}")
    instr_set["_suite_tasks"] = tasks

    # Resume guard: an out dir holds exactly one configuration. Checked before loading the policy.
    identity = {
        "policy": args.policy,
        "checkpoint": ckpt,
        "libero_adapter": adapter,
        "suite": args.suite,
        "condition": args.condition,
        "repeat_idx": args.repeat_idx,
        "seed": args.seed,
        "instr_set_sha256": hashlib.sha256(Path(args.instr_set).read_bytes()).hexdigest(),
        "n_action_steps": args.n_action_steps,
        "max_steps": max_steps,
        **exec_identity(exec_mode, gpu),
        **(identity_extra or {}),
    }
    if args.condition == CUSTOM:  # only custom identities carry it (C0–C6 identities stay as they were)
        identity["variants_dir"] = str(Path(args.variants_dir).resolve()) if args.variants_dir else "default"
    if args.backend != "libero":
        identity["backend"] = args.backend
    elif libero_env_tag() != "raw":  # raw (the P1 env) leaves the identity as it was before T009
        identity["libero_env"] = libero_env_tag()
    prev_meta = json.loads((out / "run_meta.json").read_text()) if (out / "run_meta.json").exists() else None
    check_resume(identity, prev_meta, out / "episodes.jsonl")
    return RunSpec(args, ckpt, adapter, tag, out, video_cap, max_steps, suite, instr_set, k_by_task, identity)


def plan_variants(spec: RunSpec, tokenizer: Any) -> list[tuple[int, list[Variant]]]:
    """[(task_id, variants)] in run order; prints the same [skip]/[warn] notes as before."""
    args, instr_set = spec.args, spec.instr_set
    if args.condition == CUSTOM:
        from variants.runtime import plan_custom

        ids = [x for x in args.variants.split(",") if x] if args.variants else None
        env_tag = libero_env_tag() if args.backend == "libero" else None
        ep_path = Path(args.out) / "episodes.jsonl" if getattr(args, "out", None) else None
        phr = [x for x in args.phrasing.split(",") if x] if getattr(args, "phrasing", None) else None
        return plan_custom(args.suite, ids, args.variants_dir, args.backend, env_tag, ep_path, phr)
    restrict = set(args.variants.split(",")) if args.variants else None
    out = []
    for task_id in parse_range(args.tasks):
        suite_task = instr_set["_suite_tasks"][task_id]
        entry = instr_set["_by_task"].get(task_id)
        if entry is None:
            if args.condition in ("C0", "C1", "C2"):
                entry = dict(suite_task)
            else:
                print(f"[skip] task {task_id}: not in instruction set", flush=True)
                continue
        variants = variants_for(args.condition, entry, instr_set, tokenizer, args.include_infeasible)
        if args.condition == "C0" and entry["original"] != suite_task["original"]:
            print(f"[warn] task {task_id}: JSON original != suite language; using suite language", flush=True)
            variants = [Variant("C0", "orig", suite_task["original"])]
        if restrict:
            variants = [v for v in variants if v.variant in restrict]
        if not variants:
            print(f"[skip] task {task_id}: no variants for {args.condition}", flush=True)
            continue
        out.append((task_id, variants))
    return out


def run_meta(
    spec: RunSpec, inf_meta: dict[str, Any] | None, prev_meta: dict[str, Any] | None, **extra: Any
) -> dict[str, Any]:
    now = datetime.now(UTC).isoformat()
    meta = {
        "identity": spec.identity,
        "created": prev_meta["created"] if prev_meta else now,
        "resumed": [*(prev_meta or {}).get("resumed", []), now] if prev_meta else [],
        "args": vars(spec.args),
        "checkpoint": spec.ckpt,
        "model_tag": spec.tag,
        "checkpoint_training": (
            checkpoint_training_info(spec.ckpt) if spec.args.backend == "libero" else {"backend": "mock"}
        ),
        "inference": inf_meta,
        "max_steps": spec.max_steps,
        "video": {"fps": VIDEO_FPS, "frame": [FRAME_SIDE, 2 * FRAME_SIDE], "views": ["agentview", "wrist"]},
        "seed_rule": "base*1e6 + repeat*1e4 + task*100 + init (same across conditions)",
        "scene_k": spec.k_by_task,
        "git_sha": git_sha(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "gpu": spec.identity["gpu"] if spec.identity["gpu"] != "cpu" else None,
        # raw = SC_LIBERO_RAW=1 (P1 env), fix-... = T009 env fix; runs without the key predate T009 (raw)
        "libero_env": libero_env_tag() if spec.args.backend == "libero" else None,
    }
    meta.update(extra)
    return meta


def make_env(
    args: argparse.Namespace,
    suite: Any,
    task_id: int,
    max_steps: int,
    inf_meta: dict,
    variant: Variant | None = None,
) -> Any:
    if variant is not None and variant.condition == CUSTOM:
        from variants.runtime import make_env as make_variant_env

        hw = inf_meta["env_observation_hw"]
        return make_variant_env(
            variant, suite, args.suite, args.backend, max_steps, hw, inf_meta["control_mode"]
        )
    if args.backend == "mock":
        from mock_backend import MockEnv

        return MockEnv(suite.task_info[task_id], max_steps, inf_meta["env_observation_hw"])
    env = libero().LiberoEnv(
        suite,
        task_id,
        args.suite,
        obs_type="pixels_agent_pos",
        observation_height=inf_meta["env_observation_hw"][0],
        observation_width=inf_meta["env_observation_hw"][1],
        control_mode=inf_meta["control_mode"],
        episode_length=max_steps,
    )
    if sc := os.environ.get("SC_SCENE"):  # T107: {"bddl": path, "init": path} — e.g. a LIBERO-PRO scene of this task
        from variants.generate import load_init_states

        scene = json.loads(sc)
        env._task_bddl_file = scene["bddl"]
        env._init_states = load_init_states(scene["init"])
    return env


# ---------------------------------------------------------------- main


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", choices=sorted(POLICY_CKPT), required=True)
    ap.add_argument(
        "--checkpoint",
        default=None,
        help="hub id: lerobot/pi05_libero_finetuned (default, tag pi05lib) or lerobot/pi05_base (tag pi05base)",
    )
    ap.add_argument(
        "--libero-adapter",
        default="auto",
        help="LIBERO-finetuned ckpt whose config+processors are used with --checkpoint weights. "
        "'auto': use the --policy default finetune when --checkpoint lacks LIBERO input keys; 'none': off",
    )
    ap.add_argument(
        "--model-tag", default=None, help="model label in episodes.jsonl (default from checkpoint)"
    )
    ap.add_argument("--suite", choices=list(SUITE_SHORT), required=True)
    ap.add_argument("--condition", choices=(*CONDITIONS, CUSTOM), required=True)
    ap.add_argument(
        "--instr-set",
        default=None,
        help="instruction set JSON (required; custom: default instructions/<suite>.json)",
    )
    ap.add_argument("--tasks", default="0-9")
    ap.add_argument("--episodes", type=int, default=50, help="first N init states per task")
    ap.add_argument("--init-list", default=None,
                    help="T107: comma list of init states (overrides --init-start / --episodes)")
    ap.add_argument("--init-start", type=int, default=0,
                    help="T105: run init states init_start .. init_start + episodes - 1 (held-out inits)")
    ap.add_argument("--repeat-idx", type=int, default=0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--video", default=None, help="all|none|first:N (default: all with adapter, else first:5)"
    )
    ap.add_argument("--n-action-steps", type=int, default=10, help="docs/source/libero.mdx (OpenPI setting)")
    ap.add_argument("--max-steps", type=int, default=None, help="default: lerobot TASK_SUITE_MAX_STEPS")
    ap.add_argument(
        "--variants",
        default=None,
        help="comma list to restrict variant ids (custom: variant ids to run, default all)",
    )
    ap.add_argument(
        "--phrasing",
        default=None,
        help="custom: keep only variants whose spec phrasing is in this comma list (train,bddl)",
    )
    ap.add_argument(
        "--variants-dir",
        default=None,
        help="custom: dir with <suite>/<id>.yaml + generated/ (default scripts/shortcut/variants)",
    )
    ap.add_argument("--include-infeasible", action="store_true", help="also run swaps with feasible=false")
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--num-envs",
        type=int,
        default=1,
        help="1: single env (T001 path). N>1: N env subprocesses + batched policy calls (exec_mode batched-N)",
    )
    ap.add_argument(
        "--compile", action="store_true", help="torch.compile (batched path only; off by default)"
    )
    ap.add_argument(
        "--backend", choices=BACKENDS, default="libero", help="mock = CPU fake env/policy (tests)"
    )
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if (args.num_envs != 1 or args.compile) and args.condition == CUSTOM:
        raise SystemExit(
            "--condition custom runs single-env here (or through sc-bench); --num-envs > 1 is not supported"
        )
    if args.num_envs != 1 or args.compile:
        sys.path.insert(0, str(Path(__file__).resolve().parent / "parallel"))
        from run_multi import run_single_dir

        run_single_dir(args)
        return
    if args.backend == "mock":
        sys.path.insert(0, str(Path(__file__).resolve().parent / "parallel"))
        args.device = "cpu"

    spec = prepare_run(args, "single", gpu_name(args.device))
    out = spec.out
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "run_meta.json"
    ep_path = out / "episodes.jsonl"
    prev_meta = json.loads(meta_path.read_text()) if meta_path.exists() else None

    probe_cls: Any = ContactProbe
    goal_cls: Any = GoalChecker
    if args.backend == "mock":
        from mock_backend import MockGoal, MockProbe, load_mock_policy

        policy, pre, post, env_pre, env_post, tokenizer, inf_meta = load_mock_policy(
            spec.ckpt, args.n_action_steps
        )
        probe_cls, goal_cls = MockProbe, MockGoal
    else:
        policy, pre, post, env_pre, env_post, tokenizer, inf_meta = load_policy(
            args.policy, spec.ckpt, args.suite, args.n_action_steps, args.device, libero_adapter=spec.adapter
        )
    with open(meta_path, "w") as f:
        json.dump(run_meta(spec, inf_meta, prev_meta), f, indent=2, default=str)

    done = spec.done_keys()
    run = spec.info()
    for task_id, variants in plan_variants(spec, tokenizer):
        env = make_env(args, spec.suite, task_id, spec.max_steps, inf_meta, variants[0])
        if mv := os.environ.get("SC_MOVE"):  # T106 position prior: one object moved in every episode's init state
            _MOVE.clear()
            _MOVE.update(json.loads(mv))
        if tw := os.environ.get("SC_TWIN"):  # T105 visual route: a second env of the same scene, render only
            _TWIN.update(json.loads(tw), env=make_env(args, spec.suite, task_id, spec.max_steps, inf_meta,
                                                      variants[0]))
        n_init = len(env._init_states) if env._init_states is not None else 0
        inits = ([int(x) for x in args.init_list.split(",")] if args.init_list
                 else list(range(args.init_start, args.init_start + args.episodes)))
        if max(inits) >= n_init:
            raise ValueError(f"task {task_id} has only {n_init} init states")
        for v in variants:
            orig_goal = track = None
            if v.condition == CUSTOM:
                from variants.runtime import goals_for

                new_goal, orig_goal, track = goals_for(v, args.backend)
            else:
                new_goal = goal_cls(v.goal_bddl) if v.goal_bddl else None
            for init_idx in inits:
                key = (task_id, args.condition, v.variant, init_idx, args.repeat_idx)
                if key in done:
                    continue
                ep_seed = episode_seed(args.seed, args.repeat_idx, task_id, init_idx)
                rec_video = spec.video_cap is None or inits.index(init_idx) < spec.video_cap
                t0 = time.time()
                if new_goal is not None and init_idx == inits[0]:
                    env.reset(seed=ep_seed)
                    missing = new_goal.missing_objects(env)
                    if missing:
                        raise ValueError(
                            f"{v.goal_bddl}: goal names {missing} not in scene of task {task_id}"
                        )
                res = run_episode(
                    env,
                    policy,
                    pre,
                    post,
                    env_pre,
                    env_post,
                    v,
                    init_idx,
                    ep_seed,
                    spec.max_steps,
                    new_goal,
                    rec_video,
                    spec.tag,
                    probe_cls,
                    orig_goal,
                    track,
                )
                rel = video_relpath(args.suite, task_id, v.condition, v.variant, init_idx, args.repeat_idx)
                steps_file, video_file = save_episode(out, rel, res, rec_video)
                if "wire" in res:
                    save_npz(out / "wire" / f"{rel}.npz", res.pop("wire"))
                rec = episode_record(
                    run, task_id, v, init_idx, ep_seed, res, steps_file, video_file, time.time() - t0
                )
                with open(ep_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(episode_line(rec), flush=True)
        env.close()
    print("done", out, flush=True)


if __name__ == "__main__":
    main()
