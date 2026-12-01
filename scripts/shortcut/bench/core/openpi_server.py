"""openpi backend, coordinator side (T042): `sc-bench --policy-backend openpi` starts openpi's own policy
server instead of serve/policy_server.py and builds the `hello` the adapters read.

    <openpi venv>/bin/python <openpi src>/scripts/serve_policy.py --port P \\
        policy:checkpoint --policy.config pi05_libero --policy.dir <checkpoint dir>

JAX on one GPU (CUDA_VISIBLE_DEVICES=<g>) with XLA_PYTHON_CLIENT_PREALLOCATE=false (grows as needed, so it can
share the GPU); OPENPI_DATA_HOME = where openpi caches downloads. Ready = /healthz answers (openpi's server
only listens once the policy is loaded) and the metadata frame arrives on a websocket.

Workers get SC_POLICY_BACKEND=openpi plus the client settings (bench/ours/openpi_client.py). Nothing of openpi
is imported here: this runs in the main venv.
"""

from __future__ import annotations

import json
import os
import shlex
import socket
import subprocess  # nosec B404
import time
import urllib.request
from pathlib import Path
from typing import Any

from websockets.sync.client import connect

from .protocol import ACTION_DIM, ORIENT_RAW, STATE_DIM, unpackb

SERVER_TIMEOUT_S = 1800
ACTION_HORIZON = 10  # pi05_libero: Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run(cmd: list[str], **kw: Any) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, **kw).strip()  # nosec B603
    except Exception:
        return ""


def openpi_versions(venv: Path) -> dict[str, str]:
    """jax / jaxlib / cuda plugin / openpi-client versions of the openpi venv (dist-info, no import)."""
    code = (
        "import json, importlib.metadata as m\n"
        "out = {}\n"
        "for d in ('jax', 'jaxlib', 'jax-cuda12-plugin', 'flax', 'openpi-client', 'numpy'):\n"
        "    try: out[d] = m.version(d)\n"
        "    except Exception: out[d] = None\n"
        "print(json.dumps(out))"
    )
    raw = _run([str(venv / "bin" / "python"), "-c", code])
    return json.loads(raw) if raw else {}


def gpu_name(gpu: str) -> str:
    out = _run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", gpu])
    return out.splitlines()[0].strip() if out else "unknown"


def client_settings(args: Any) -> dict[str, Any]:
    """What the worker does, written into hello / run_meta (main.py of the pinned commit)."""
    return {
        "source": "examples/libero/main.py",
        "images": "agentview + wrist, rotated 180° ([::-1, ::-1]), image_tools.resize_with_pad, convert_to_uint8",
        "resize": args.openpi_resize,
        "render_hw": [args.openpi_render, args.openpi_render],
        "state": "eef pos + _quat2axisangle(eef quat) + gripper qpos (8, float64; dropped by pi05_libero)",
        "prompt": "str(instruction)",
        "replan_steps": args.openpi_replan_steps,
        "num_steps_wait": "10 dummy steps [0]*6+[-1] in lerobot LiberoEnv.reset (num_steps_wait=10)",
        "action": "action_chunk[:replan_steps], float64",
    }


class OpenpiServerProc:
    """ServerProc look-alike (wait_ready() → {"url", "hello"}; stop())."""

    def __init__(self, gpu: str, args: Any, ctx: Any):
        self.gpu, self.args, self.ctx = gpu, args, ctx
        sdir = ctx.run_dir / "servers"
        sdir.mkdir(parents=True, exist_ok=True)
        self.port = free_port()
        src, venv = Path(args.openpi_src), Path(args.openpi_venv)
        env = dict(os.environ)
        env.update(
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
            CUDA_VISIBLE_DEVICES=gpu,
            XLA_PYTHON_CLIENT_PREALLOCATE="false",
            OPENPI_DATA_HOME=str(args.openpi_data_home),
            TOKENIZERS_PARALLELISM="false",
        )
        for k in ("VIRTUAL_ENV", "PYTHONPATH", "UV_PROJECT_ENVIRONMENT"):
            env.pop(k, None)  # the main venv's must not leak into openpi's interpreter
        if args.openpi_mem_fraction:
            env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(args.openpi_mem_fraction)
        cmd = [
            str(venv / "bin" / "python"), str(src / "scripts" / "serve_policy.py"), "--port", str(self.port),
            "policy:checkpoint", "--policy.config", args.openpi_config, "--policy.dir", str(args.openpi_ckpt),
        ]  # fmt: skip
        self.log = open(sdir / f"gpu{gpu}.log", "a")  # noqa: SIM115
        self.log.write(f"\n[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {shlex.join(cmd)}\n")
        self.log.flush()
        self.proc = subprocess.Popen(  # nosec B603
            cmd, env=env, cwd=str(src), stdout=self.log, stderr=subprocess.STDOUT
        )
        self.url = f"ws://127.0.0.1:{self.port}"

    def _healthy(self) -> bool:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/healthz", timeout=5) as r:  # nosec B310
                return bool(r.status == 200)
        except Exception:
            return False

    def wait_ready(self) -> dict[str, Any]:
        deadline = time.monotonic() + SERVER_TIMEOUT_S
        while not self._healthy():
            if self.proc.poll() is not None:
                raise SystemExit(
                    f"openpi server on GPU {self.gpu} exited ({self.proc.returncode}); see {self.log.name}"
                )
            if time.monotonic() > deadline:
                raise SystemExit(f"openpi server on GPU {self.gpu} not ready after {SERVER_TIMEOUT_S} s")
            time.sleep(2.0)
        with connect(self.url, max_size=None, compression=None, open_timeout=60) as ws:
            raw = ws.recv()
        metadata = unpackb(raw) if isinstance(raw, bytes) else {"raw": str(raw)}
        return {"url": self.url, "hello": self.hello(metadata)}

    def hello(self, metadata: dict[str, Any]) -> dict[str, Any]:
        a = self.args
        src, venv = Path(a.openpi_src), Path(a.openpi_venv)
        vers = openpi_versions(venv)
        commit = _run(["git", "-C", str(src), "rev-parse", "HEAD"])
        dirty = _run(["git", "-C", str(src), "status", "--porcelain", "--untracked-files=no"])
        return {
            "protocol_version": "openpi-websocket",
            "via": "openpi_server",
            "policy_backend": "openpi",
            "policy_type": "pi05",
            "ckpt": str(a.openpi_ckpt),
            "ckpt_id": self.ctx.ckpt["ckpt_id"],
            "exec_mode": "openpi",
            "exec": {
                "exec_mode": "openpi",  # batch-1 calls, served one at a time; one jax rng stream per server
                "gpu": gpu_name(self.gpu),
                "torch": f"jax-{vers.get('jax')}",
                "cuda": f"jax-cuda12-plugin-{vers.get('jax-cuda12-plugin')}",
            },
            "action_dim": ACTION_DIM,
            "state_dim": STATE_DIM,
            "chunk_size": ACTION_HORIZON,
            "n_action_steps": a.openpi_replan_steps,
            "image_keys": {"image": "observation/image", "image2": "observation/wrist_image"},
            "image_orientation": ORIENT_RAW,  # the worker sends raw renders through main.py's processing
            "image_hw": [a.openpi_render, a.openpi_render],
            "control_mode": "relative",
            "requires_step": False,
            "inference": None,
            "openpi": {
                "src": str(src),
                "commit": commit,
                "dirty": bool(dirty),
                "venv": str(venv),
                "versions": vers,
                "config": a.openpi_config,
                "checkpoint": str(a.openpi_ckpt),
                "checkpoint_source": a.openpi_ckpt_source,
                "data_home": str(a.openpi_data_home),
                "server_cmd": "scripts/serve_policy.py policy:checkpoint",
                "xla": {"XLA_PYTHON_CLIENT_PREALLOCATE": "false", "mem_fraction": a.openpi_mem_fraction},
                "server_metadata": metadata,
                "client": client_settings(a),
            },
        }

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.log.close()


def worker_env(args: Any) -> dict[str, str]:
    """Environment the ours workers need for the openpi client."""
    return {
        "SC_POLICY_BACKEND": "openpi",
        "SC_OPENPI_CLIENT_SRC": str(Path(args.openpi_src) / "packages" / "openpi-client" / "src"),
        "SC_OPENPI_RESIZE": str(args.openpi_resize),
        "SC_OPENPI_REPLAN_STEPS": str(args.openpi_replan_steps),
    }
