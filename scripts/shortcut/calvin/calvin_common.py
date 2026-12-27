"""CALVIN environment glue for the circuit-tracing experiments (T088).

The simulator runs in the overlay venv /data0/woosung/calvin/venv (base: the sc-layout venv, plus pybullet,
gym 0.26, numpy-quaternion and pyhash; see phase27/README.md). CALVIN sources live under CALVIN_SRC
(default /data0/woosung/calvin/src): mees/calvin (calvin_env, calvin_models confs) and RLinf/RLinf (the
render config RLinf evaluates its π0.5 CALVIN checkpoints with: static camera 200x200, gripper camera 84x84,
EGL, 30 Hz control, scene D).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

CALVIN_SRC = Path(os.environ.get("CALVIN_SRC", "/data0/woosung/calvin/src"))
RLINF_CFG = CALVIN_SRC / "RLinf/rlinf/envs/sim/calvin/calvin_cfg/.hydra"
CALVIN_CONF = CALVIN_SRC / "calvin/calvin_models/conf"
EGL_VENDOR = Path.home() / ".cache" / "shortcut_libero" / "10_nvidia.json"  # made by common._use_nvidia_egl


def _use_nvidia_egl() -> None:
    if "__EGL_VENDOR_LIBRARY_FILENAMES" in os.environ:
        return
    if not EGL_VENDOR.exists():
        EGL_VENDOR.parent.mkdir(parents=True, exist_ok=True)
        EGL_VENDOR.write_text('{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}\n')
    os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(EGL_VENDOR)


def make_env(scene: str = "D", use_egl: bool = True) -> Any:
    """PlayTableSimEnv with RLinf's render config; `scene` A/B/C/D swaps the table layout."""
    _use_nvidia_egl()
    if use_egl and "EGL_VISIBLE_DEVICES" not in os.environ:  # T105: pybullet's EGL plugin renders on EGL device 0
        import sys  # unless told otherwise, and EGL device order != GPU order: pin the CUDA-visible GPU

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import egl_device

        if (egl := egl_device.visible_gpu_egl_index()) is not None:
            os.environ["EGL_VISIBLE_DEVICES"] = str(egl)
    import hydra
    from omegaconf import OmegaConf

    conf = OmegaConf.load(RLINF_CFG / "merged_config.yaml")
    if scene != "D":
        conf.scene = OmegaConf.load(RLINF_CFG / f"calvin_scene_{scene}.yaml")
    conf.env.use_egl = use_egl
    return hydra.utils.instantiate(conf.env, show_gui=False, use_vr=False, use_scene_info=True)


def task_oracle() -> Any:
    import hydra
    from omegaconf import OmegaConf

    return hydra.utils.instantiate(OmegaConf.load(CALVIN_CONF / "callbacks/rollout/tasks/new_playtable_tasks.yaml"))


def annotations(split: str = "validation") -> dict[str, list[str]]:
    """task -> instructions. 'validation' (one per task) is what the ABC->D benchmark evaluates with."""
    from omegaconf import OmegaConf

    name = "new_playtable_validation.yaml" if split == "validation" else "new_playtable.yaml"
    return {k: list(v) for k, v in OmegaConf.load(CALVIN_CONF / "annotations" / name).items()}


def initial_state(cond: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    from calvin_vendor import get_env_state_for_initial_condition

    return get_env_state_for_initial_condition(cond)


def eval_sequences(n: int) -> list[tuple[dict[str, Any], tuple[str, ...]]]:
    """The standard CALVIN 5-task chains (seeded; identical to calvin_agent / RLinf get_sequences)."""
    from calvin_vendor import get_sequences

    return get_sequences(n)


def obs_images(obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """(static 200x200x3, gripper 84x84x3) uint8. pybullet without numpy returns int64 arrays."""
    rgb = obs["rgb_obs"]
    return rgb["rgb_static"].astype(np.uint8), rgb["rgb_gripper"].astype(np.uint8)


def solved(oracle: Any, start_info: dict[str, Any], info: dict[str, Any], task: str) -> bool:
    return len(oracle.get_task_info_for_set(start_info, info, {task})) > 0


def solved_any(oracle: Any, start_info: dict[str, Any], info: dict[str, Any]) -> set[str]:
    """Every CALVIN task completed between the two infos (the oracle checks all 34)."""
    return set(oracle.get_task_info(start_info, info))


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
        print(f"[calvin] GPU {gpu} lock busy, waiting ...", flush=True)
        fcntl.flock(f, fcntl.LOCK_EX)
    print(f"[calvin] GPU {gpu} lock held", flush=True)
