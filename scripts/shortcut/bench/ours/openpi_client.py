"""openpi backend, worker side (T042): the `ours` worker talks to openpi's own policy server
(`scripts/serve_policy.py policy:checkpoint --policy.config pi05_libero ...`) with openpi's websocket client.

Client-side processing is openpi's `examples/libero/main.py` (pinned clone, commit in bench_meta.json):
  - images: agentview / wrist rotated 180° (`[::-1, ::-1]`), `image_tools.resize_with_pad` to `resize` (224),
    `image_tools.convert_to_uint8`; render size 256 (set by the runner through hello["image_hw"])
  - state: eef pos + `_quat2axisangle(eef quat)` (float64 robosuite formula, copied verbatim below) + gripper
    qpos; pi05_libero drops it on the server (discrete_state_input=False, no state_proj in π0.5)
  - prompt: the episode's instruction text, `str(...)`
  - a new chunk every `replan_steps` (5) actions: `action_chunk[:replan_steps]`
  - the 10 settle steps with `[0]*6 + [-1]` are lerobot's LiberoEnv.reset (num_steps_wait=10, same action)
The env side (BDDLs, init states, seeds, goal tracking, videos, step logs) stays our EpisodeStepper.

`openpi_client` is imported from the clone (`<openpi src>/packages/openpi-client/src`, pure python:
numpy, msgpack, pillow, websockets), not re-implemented. Test: tests/test_openpi_client.py checks that
`openpi_element` builds the same arrays as main.py's own lines for a stored LIBERO observation.
"""

from __future__ import annotations

import math
import os
import sys
import time
from typing import Any

import numpy as np

ENV_SRC = "SC_OPENPI_CLIENT_SRC"  # <openpi src>/packages/openpi-client/src
ENV_RESIZE = "SC_OPENPI_RESIZE"
ENV_REPLAN = "SC_OPENPI_REPLAN_STEPS"


def import_openpi_client(src: str | None = None) -> tuple[Any, Any]:
    """(image_tools, websocket_client_policy) from the pinned openpi clone."""
    src = src or os.environ.get(ENV_SRC)
    if not src:
        raise RuntimeError(f"${ENV_SRC} is not set (openpi-client source dir of the pinned openpi clone)")
    if src not in sys.path:
        sys.path.insert(0, src)
    from openpi_client import image_tools, websocket_client_policy

    return image_tools, websocket_client_policy


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Verbatim from openpi examples/libero/main.py (itself copied from robosuite). Note: clips quat[3] in
    place, as the original does (main.py passes obs["robot0_eef_quat"] directly)."""
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def openpi_element(
    agentview: np.ndarray,
    wrist: np.ndarray,
    eef_pos: np.ndarray,
    eef_quat: np.ndarray,
    gripper_qpos: np.ndarray,
    instruction: str,
    resize: int,
    image_tools: Any,
) -> dict[str, Any]:
    """The `element` dict of main.py from raw (upside-down) LIBERO renders and robot state."""
    img = np.ascontiguousarray(agentview[::-1, ::-1])
    wrist_img = np.ascontiguousarray(wrist[::-1, ::-1])
    img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, resize, resize))
    wrist_img = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist_img, resize, resize))
    return {
        "observation/image": img,
        "observation/wrist_image": wrist_img,
        "observation/state": np.concatenate((eef_pos, _quat2axisangle(eef_quat), gripper_qpos)),
        "prompt": str(instruction),
    }


def element_from_env_obs(
    obs: dict[str, Any], instruction: str, resize: int, image_tools: Any
) -> dict[str, Any]:
    """lerobot LiberoEnv(obs_type="pixels_agent_pos") observation → main.py element. LiberoEnv's
    pixels image / image2 are robosuite's agentview_image / robot0_eye_in_hand_image unchanged, and
    robot_state eef pos / quat, gripper qpos are robot0_eef_pos / robot0_eef_quat / robot0_gripper_qpos."""
    rs = obs["robot_state"]
    return openpi_element(
        obs["pixels"]["image"],
        obs["pixels"]["image2"],
        rs["eef"]["pos"],
        np.array(rs["eef"]["quat"], copy=True),  # main.py clips the env's own array; keep the obs intact
        rs["gripper"]["qpos"],
        instruction,
        resize,
        image_tools,
    )


class OpenpiEpisodeClient:
    """PolicyClient look-alike for the ours worker (reset / infer / end / server_ms / close), backed by
    openpi's WebsocketClientPolicy. Episodes need no server state: reset/end are no-ops (as in main.py;
    openpi's policy keeps one rng stream for the server, split per call)."""

    def __init__(self, url: str, resize: int, replan_steps: int, src: str | None = None):
        self.image_tools, wcp = import_openpi_client(src)
        self.resize, self.replan_steps = int(resize), int(replan_steps)
        self._policy = wcp.WebsocketClientPolicy(url)
        self.info = self._policy.get_server_metadata()
        self.server_ms = 0.0
        self.calls = 0
        self.last_activations: str | None = None

    @classmethod
    def from_env(cls, url: str) -> OpenpiEpisodeClient:
        return cls(url, int(os.environ.get(ENV_RESIZE, "224")), int(os.environ.get(ENV_REPLAN, "5")))

    def obs_from_env(self, obs: dict[str, Any]) -> dict[str, Any]:
        return {"env_obs": obs}  # element is built in infer (needs the instruction)

    def reset(self, episode_id: str, episode_seed: int, instruction: str, **_: Any) -> None:
        return None

    def infer(self, episode_id: str, obs: dict[str, Any], instruction: str, step: bool = False) -> np.ndarray:
        if step:
            raise ValueError("openpi backend: step mode is not supported")
        element = element_from_env_obs(obs["env_obs"], instruction, self.resize, self.image_tools)
        tic = time.perf_counter()
        resp = self._policy.infer(element)
        chunk = np.asarray(resp["actions"])
        assert len(chunk) >= self.replan_steps, (
            f"We want to replan every {self.replan_steps} steps, but policy only predicts {len(chunk)} steps."
        )
        timing = resp.get("server_timing") or {}
        self.server_ms += float(timing.get("infer_ms", (time.perf_counter() - tic) * 1000))
        self.calls += 1
        # main.py: env.step(action.tolist()) → float64 list; LiberoEnv.step wants a 1-d array (same values)
        return np.asarray(chunk[: self.replan_steps], dtype=np.float64)

    def end(self, episode_id: str) -> None:
        return None

    def close(self) -> None:
        ws = getattr(self._policy, "_ws", None)
        if ws is not None:
            ws.close()
