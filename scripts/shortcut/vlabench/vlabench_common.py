"""VLABench environment glue for T089 (runs in the overlay venv /data0/woosung/vlabench_pi05/venv).

Mirrors VLABench.evaluation.evaluator.Evaluator.evaluate_single_episode + the fork's examples/vlabench/eval.py
client, with three deliberate differences that do not change the rollout:
  * observations render only the three RGB cameras the policy reads (0 = second_image, 2 = image, 3 = wrist),
    at the evaluator's 480x480, instead of RGB + depth + segmentation for all four;
  * every load_env starts from a pristine copy of TASK_CONFIG / ROBOT_CONFIG: load_env does
    `TASK_CONFIG["default"].update(task_config)` in place, so in one process the settings of the previous task
    (e.g. add_condiment's engine {"option": {"impratio": 2}}) leak into the next. The official script runs one
    process per (track, task), which is what the pristine copy reproduces;
  * besides the env's own termination (= the instructed target's condition set) we evaluate the same condition
    set for every other candidate object of the scene each step, so a rollout reports which object it served.
"""

from __future__ import annotations

import copy
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

VLABENCH = Path("/workspace/VLABench")
os.environ.setdefault("VLABENCH_ROOT", str(VLABENCH / "VLABench"))
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import egl_device  # noqa: E402

egl_device.use_nvidia_egl()
egl_device.pin_device(robosuite=False)  # before dm_control makes its EGL display (EGL device order != GPU order)

TASKS = (
    "select_painting",
    "select_book",
    "select_drink",
    "select_chemistry_tube",
    "select_poker",
    "select_mahjong",
    "select_toy",
    "select_fruit",
    "add_condiment",
    "insert_flower",
)
MAX_STEPS = {"select_poker": 100, "select_painting": 100, "add_condiment": 300}  # task_config.json evaluation
CAMS = (2, 0, 3)  # image, second_image, wrist (policy slot order)
RES = 480

_PRISTINE: dict[str, Any] = {}


def _use_nvidia_egl() -> None:
    """Prefer the NVIDIA EGL vendor (same as calvin_common)."""
    vendor = Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    if vendor.exists():
        os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", str(vendor))


def track_configs(track: str = "track_1_in_distribution") -> dict[str, list[dict]]:
    """A VLABench track's fixed episode configs, or (T105) a .json path of generated scenes in the same format."""
    path = Path(track) if track.endswith(".json") else VLABENCH / "VLABench/configs/evaluation/tracks" / f"{track}.json"
    return json.loads(path.read_text())


def make_env(task: str, episode_config: dict) -> Any:
    """load_env(task, episode_config, random_init=False, eval=False, run_mode="eval") + reset, as the evaluator."""
    _use_nvidia_egl()
    import importlib

    import VLABench.envs as E

    importlib.import_module("VLABench.robots")  # registers robots (eval.py: from VLABench.robots import *)
    importlib.import_module("VLABench.tasks")  # registers tasks

    if not _PRISTINE:
        _PRISTINE["task"] = copy.deepcopy(E.TASK_CONFIG)
        _PRISTINE["robot"] = copy.deepcopy(E.ROBOT_CONFIG)
    E.TASK_CONFIG.clear()
    E.TASK_CONFIG.update(copy.deepcopy(_PRISTINE["task"]))
    E.ROBOT_CONFIG.clear()
    E.ROBOT_CONFIG.update(copy.deepcopy(_PRISTINE["robot"]))
    env = E.load_env(task, episode_config=copy.deepcopy(episode_config), random_init=False, eval=False, run_mode="eval")
    env.reset()
    return env


def observe(env: Any) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    """((image, second_image, wrist) uint8 480x480x3, ee_state)."""
    imgs = tuple(np.asarray(env.render(camera_id=c, height=RES, width=RES), dtype=np.uint8) for c in CAMS)
    return imgs, np.asarray(env.robot.get_ee_state(env.physics), dtype=np.float64)


def step(env: Any, action: np.ndarray, robot_frame: np.ndarray) -> bool:
    """eval.py Pi0.predict tail + evaluator ee branch (max_substeps=1). action = absolute 7-d in the state frame.
    Returns timestep.last() (the env's own success)."""
    from VLABench.utils.utils import euler_to_quaternion

    pos = np.asarray(action[:3], dtype=np.float64) + robot_frame
    euler = np.asarray(action[3:6], dtype=np.float64)
    grip = np.ones(2) * 0.04 if action[6] >= 0.1 else np.zeros(2)
    quat = euler_to_quaternion(*euler)
    _, qpos = env.robot.get_qpos_from_ee_pos(physics=env.physics, pos=pos, quat=quat)
    ts = env.step(np.concatenate([qpos, grip]))
    return bool(ts.last())


# ----------------------------------------------------------------------------------------------- candidates


def _components(cfg: dict) -> list[dict]:
    return cfg["task"]["components"]


def candidates(task: str, cfg: dict) -> dict[str, dict]:
    """{entity: {"surface": text in the instruction, "conditions": condition config}} for every object of the scene
    that could be the instruction's target, the configured target first."""
    t = cfg["task"]
    comps = _components(cfg)
    names = [c["name"] for c in comps]
    target = t["target_entity"][0]
    instr = t["instructions"] if isinstance(t["instructions"], str) else t["instructions"][0]
    conds = t["conditions"]
    out: dict[str, dict] = {}
    if task == "select_painting":
        # components: button_i followed by its painting "<style>_painting"; instruction uses style.lower()
        pairs = [(names[i - 1], n[: -len("_painting")]) for i, n in enumerate(names) if n.endswith("_painting")]
        tgt = target.lower()
        for button, style in sorted(pairs, key=lambda p: p[1] != tgt):
            out[style] = {"surface": style, "conditions": {"press_button": {"target_button": button}}}
        if tgt not in out or out[tgt]["conditions"] != conds:
            raise ValueError(f"painting mapping mismatch: {pairs} {target} {conds}")
        return out
    cls = {c["name"]: c.get("class") for c in comps}
    pool = [n for n in names if cls[n] == cls[target]]
    pool.sort(key=lambda n: n != target)
    for n in pool:
        surface = n.replace("_", " ") if task in ("select_poker", "select_mahjong") else n
        out[n] = {"surface": surface, "conditions": _swap(conds, target, n)}
    return out


def _swap(obj: Any, old: str, new: str) -> Any:
    if isinstance(obj, dict):
        return {k: _swap(v, old, new) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_swap(v, old, new) for v in obj]
    return new if obj == old else obj


def instruction(cfg: dict) -> str:
    t = cfg["task"]["instructions"]
    return t if isinstance(t, str) else t[0]


def swap_instruction(text: str, old_surface: str, new_surface: str) -> str:
    n = len(re.findall(re.escape(old_surface), text))
    if n != 1:
        raise ValueError(f"{old_surface!r} occurs {n}x in {text!r}")
    return text.replace(old_surface, new_surface)


class Oracle:
    """Condition sets of every candidate, built exactly like DmTask.init_conditions."""

    def __init__(self, env: Any, cands: dict[str, dict]) -> None:
        from VLABench.tasks.condition import ConditionSet
        from VLABench.utils.register import register

        task = env.task
        self.sets = {}
        for name, c in cands.items():
            built = []
            for key, spec in copy.deepcopy(c["conditions"]).items():
                cls = register.load_condition(key)
                for k, v in spec.items():
                    if k == "robot":
                        spec[k] = task.robot
                    elif k in ("positions", "target_pos_range"):
                        continue
                    elif isinstance(v, str):
                        spec[k] = task.entities.get(v, None)
                    elif isinstance(v, list):
                        spec[k] = [task.entities.get(e, None) for e in v]
                built.append(cls(**spec))
            self.sets[name] = ConditionSet(built)

    def met(self, physics: Any) -> list[str]:
        return [n for n, s in self.sets.items() if s.is_met(physics)]


def gpu_lock(stack: Any, gpu: int) -> None:
    """Hold /queue/locks/<uuid>.lock for `gpu` for the life of `stack` (same lock files as sc_train)."""
    import fcntl
    import subprocess  # nosec

    lock_dir = Path(os.environ.get("SC_GPU_LOCK_DIR", "/queue/locks"))
    if not lock_dir.is_dir():
        return
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True, text=True, check=True
    ).stdout  # nosec
    uuid = dict(line.split(", ") for line in out.strip().splitlines())[str(gpu)]
    f = stack.enter_context(open(lock_dir / f"{uuid}.lock", "a"))  # noqa: SIM115
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"[vlabench] GPU {gpu} lock busy, waiting ...", flush=True)
        fcntl.flock(f, fcntl.LOCK_EX)
    print(f"[vlabench] GPU {gpu} lock held", flush=True)
