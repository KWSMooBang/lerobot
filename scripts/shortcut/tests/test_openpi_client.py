"""T042 openpi backend, CPU: the worker's client-side observation / prompt / action handling equals openpi's
examples/libero/main.py for one stored LIBERO observation (fixtures/libero_goal_t0_i0_obs.npz,
fixtures/make_libero_obs.py).

The reference is main.py itself: its `_quat2axisangle` and the lines that build `img`, `wrist_img` and
`element` are cut out of the pinned clone's source with `ast` and executed on the same raw observation.
Needs the openpi clone ($SC_OPENPI_SRC, default /data0/woosung/datasets/VLA-shortcut-exps/openpi/src); skipped
without it.

    uv run --extra shortcut-bench pytest scripts/shortcut/tests/test_openpi_client.py -q
"""

from __future__ import annotations

import ast
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

SHORTCUT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SHORTCUT))

from bench.ours import openpi_client as oc  # noqa: E402

OPENPI_SRC = Path(os.environ.get("SC_OPENPI_SRC", "/data0/woosung/datasets/VLA-shortcut-exps/openpi/src"))
MAIN_PY = OPENPI_SRC / "examples" / "libero" / "main.py"
CLIENT_SRC = OPENPI_SRC / "packages" / "openpi-client" / "src"
FIXTURE = SHORTCUT / "tests" / "fixtures" / "libero_goal_t0_i0_obs.npz"

pytestmark = pytest.mark.skipif(not MAIN_PY.exists(), reason=f"openpi clone not at {OPENPI_SRC}")


def _raw_obs() -> dict[str, Any]:
    d = np.load(FIXTURE)
    return {k: np.array(d[k]) for k in d.files}


def _main_py_reference(raw: dict[str, Any], prompt: str, resize: int) -> dict[str, Any]:
    """Run main.py's own statements (img / wrist_img / element, and _quat2axisangle) on `raw`."""
    tree = ast.parse(MAIN_PY.read_text())
    q2a = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_quat2axisangle")
    stmts: dict[str, ast.stmt] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("img", "wrist_img", "element"):
                stmts.setdefault(name + str(len([k for k in stmts if k.startswith(name)])), node)
    order = ["img0", "wrist_img0", "img1", "wrist_img1", "element0"]
    assert sorted(stmts) == sorted(order), f"main.py changed shape: {sorted(stmts)}"
    image_tools, _ = oc.import_openpi_client(str(CLIENT_SRC))
    ns: dict[str, Any] = {
        "np": np,
        "math": math,
        "image_tools": image_tools,
        "obs": raw,
        "args": SimpleNamespace(resize_size=resize),
        "task_description": prompt,
    }
    mod = ast.Module(body=[q2a, *(stmts[k] for k in order)], type_ignores=[])
    exec(compile(ast.fix_missing_locations(mod), str(MAIN_PY), "exec"), ns)  # nosec B102 (pinned clone)
    return ns["element"]


def _lerobot_obs(raw: dict[str, Any]) -> dict[str, Any]:
    """LiberoEnv(obs_type="pixels_agent_pos") layout of the same raw robosuite observation."""
    return {
        "pixels": {"image": raw["agentview_image"], "image2": raw["robot0_eye_in_hand_image"]},
        "robot_state": {
            "eef": {"pos": raw["robot0_eef_pos"], "quat": raw["robot0_eef_quat"]},
            "gripper": {"qpos": raw["robot0_gripper_qpos"]},
        },
    }


def test_element_matches_main_py() -> None:
    raw = _raw_obs()
    prompt = str(raw.pop("instruction"))
    assert raw["agentview_image"].shape == (256, 256, 3)
    ref = _main_py_reference({k: v.copy() for k, v in raw.items()}, prompt, 224)
    image_tools, _ = oc.import_openpi_client(str(CLIENT_SRC))
    ours = oc.element_from_env_obs(_lerobot_obs(raw), prompt, 224, image_tools)
    assert (
        set(ours)
        == set(ref)
        == {"observation/image", "observation/wrist_image", "observation/state", "prompt"}
    )
    for k in ("observation/image", "observation/wrist_image", "observation/state"):
        assert ours[k].dtype == ref[k].dtype, k
        assert ours[k].shape == ref[k].shape, k
        np.testing.assert_array_equal(ours[k], ref[k], err_msg=k)
    assert ours["observation/image"].shape == (224, 224, 3)
    assert ours["observation/state"].shape == (8,)
    assert ours["prompt"] == ref["prompt"] == prompt
    # the env's own quaternion is not clipped in place by our copy
    np.testing.assert_array_equal(_raw_obs()["robot0_eef_quat"], raw["robot0_eef_quat"])


def test_images_are_rotated_and_padded() -> None:
    raw = _raw_obs()
    image_tools, _ = oc.import_openpi_client(str(CLIENT_SRC))
    el = oc.openpi_element(
        raw["agentview_image"], raw["robot0_eye_in_hand_image"], raw["robot0_eef_pos"],
        raw["robot0_eef_quat"].copy(), raw["robot0_gripper_qpos"], "x", 256, image_tools,
    )  # fmt: skip
    # resize to the render size is the identity, so only the 180° rotation remains
    np.testing.assert_array_equal(el["observation/image"], raw["agentview_image"][::-1, ::-1])


class _FakePolicy:
    def __init__(self) -> None:
        self.seen: list[dict[str, Any]] = []

    def infer(self, element: dict[str, Any]) -> dict[str, Any]:
        self.seen.append(element)
        return {
            "actions": np.arange(70, dtype=np.float32).reshape(10, 7) / 7,
            "server_timing": {"infer_ms": 3.0},
        }


def test_client_replans_every_5() -> None:
    raw = _raw_obs()
    prompt = str(raw.pop("instruction"))
    c = oc.OpenpiEpisodeClient.__new__(oc.OpenpiEpisodeClient)
    c.image_tools, _ = oc.import_openpi_client(str(CLIENT_SRC))
    c.resize, c.replan_steps, c.server_ms, c.calls = 224, 5, 0.0, 0
    c._policy = _FakePolicy()
    acts = c.infer("e", c.obs_from_env(_lerobot_obs(raw)), prompt)
    full = np.arange(70, dtype=np.float32).reshape(10, 7) / 7
    assert acts.shape == (5, 7) and acts.dtype == np.float64
    # main.py: env.step(action.tolist()) of the first replan_steps rows
    assert [a.tolist() for a in acts] == [a.tolist() for a in full[:5]]
    assert c.calls == 1 and c.server_ms == 3.0
    assert c._policy.seen[0]["prompt"] == prompt
