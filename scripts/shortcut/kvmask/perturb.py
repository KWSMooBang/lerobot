"""KV-masking stage 0-b: LIBERO-Plus-style visual perturbations on vanilla LIBERO, with a clean "twin" render.

LIBERO-Plus (arXiv 2510.13626) bakes camera / lighting changes into the MuJoCo model and corrupts the agentview image
after rendering. The same kinds of change are applied here to lerobot's LiberoEnv in-process, so that at any moment
the *same simulator state* can also be rendered with the original camera and lights (twin_clean_obs) — the donor of
a clean prefix for closed-loop patching (patch_hooks "source": "twin").

SC_PERTURB='<json>':
  {"camera": {"yaw": deg, "pitch": deg, "dist": scale},  # agentview pose, rotated about the vertical axis through the
                                                         # point the optical axis hits at the objects' height (yaw),
                                                         # about the horizontal axis through it (pitch, + = steeper),
                                                         # and moved along the axis (dist scale)
   "light": {"diffuse": s, "color": [r, g, b], "ambient": a, "dir": [x, y, z]},  # scene lights (+ headlight ambient)
   "noise": {"gaussian": sigma, "seed": n}}              # agentview image only (as LIBERO-Plus), uint8 0..255 scale
Any subset of keys. The wrist camera is never changed (LIBERO-Plus camera / noise variants change agentview only;
lighting changes both views, as in LIBERO-Plus).
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

AGENT = "agentview"
AGENT_IMG = "agentview_image"


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:  # MuJoCo (w, x, y, z)
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _axis_quat(axis: np.ndarray, deg: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    h = np.deg2rad(deg) / 2
    return np.array([np.cos(h), *(np.sin(h) * axis)])


def _quat_mat(q: np.ndarray) -> np.ndarray:
    return np.stack([_rot(q, e) for e in np.eye(3)], 1)  # columns = rotated basis vectors


def _rot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = np.array([0.0, *v])
    qc = q * np.array([1, -1, -1, -1])
    return _quat_mul(_quat_mul(q, qv), qc)[1:]


class Perturber:
    """Holds the original and the perturbed model parameters of one LiberoEnv.

    robosuite samples camera observables at a sub-step of each control step (not at its end), so re-rendering the
    state afterwards does not reproduce the policy's observation. The camera sensors are therefore wrapped: whenever
    robosuite renders agentview / wrist, the perturbed image is rendered and, right after, the clean one from the same
    simulator state (original camera and lights); the clean one is kept for twin_clean_obs. The perturbed parameters
    are (re)applied inside the sensor, so a hard reset's freshly built model is perturbed before its first frame.
    """

    CAMS = (AGENT_IMG, "robot0_eye_in_hand_image")

    def __init__(self, env: Any, spec: dict[str, Any]):
        self.env = env
        self.spec = spec
        self.render_change = bool(spec.get("camera") or spec.get("light"))
        self.rng = np.random.default_rng(int(spec.get("noise", {}).get("seed", 0)))
        self.clean: dict[str, np.ndarray] = {}
        self.last_raw: dict[str, Any] | None = None
        self._fmt = env._format_raw_obs
        env._format_raw_obs = self._format_wrapped
        env.twin_clean_obs = self.twin_clean_obs
        env.perturber = self
        self._orig_ensure_env = env._ensure_env
        env._ensure_env = self._ensure_env_wrapped
        if env._env is not None:
            self._install(env._env.env)

    # -- sensor wrapping
    def _ensure_env_wrapped(self) -> None:
        new = self.env._env is None
        self._orig_ensure_env()
        if new or not getattr(self.env._env.env, "_sc_perturb_installed", False):
            self._install(self.env._env.env)
            if new:  # _ensure_env already reset once with unwrapped sensors: refresh the cached observation
                self.env._env.env._get_observations(force_update=True)

    def _install(self, rs: Any) -> None:
        orig_setup = rs._setup_observables

        def setup_wrapped() -> Any:
            obs = orig_setup()
            for name in self.CAMS:
                if name in obs:
                    obs[name]._sensor = self._wrap(name, obs[name]._sensor)
            return obs

        rs._setup_observables = setup_wrapped
        for name in self.CAMS:
            if name in rs._observables:
                rs._observables[name]._sensor = self._wrap(name, rs._observables[name]._sensor)
        rs._sc_perturb_installed = True

    def _wrap(self, name: str, fn: Any) -> Any:
        if getattr(fn, "_sc_wrapped", False):
            return fn

        def sensor(obs_cache: dict) -> Any:
            self._ensure()
            val = fn(obs_cache)
            if self.render_change:
                m = self._sim().model
                self._write(m, self.orig)
                try:
                    self.clean[name] = np.array(fn(dict(obs_cache)))
                finally:
                    self._write(m, self.pert)
            else:
                self.clean[name] = val
            return val

        for attr in ("__modality__",):
            if hasattr(fn, attr):
                setattr(sensor, attr, getattr(fn, attr))
        sensor.__name__ = getattr(fn, "__name__", "camera_rgb")
        sensor._sc_wrapped = True
        return sensor

    # -- model parameters
    def _sim(self) -> Any:
        return self.env._env.env.sim

    def _read(self, m: Any) -> dict[str, np.ndarray]:
        cid = m.camera_name2id(AGENT)
        return {"cam_pos": m.cam_pos[cid].copy(), "cam_quat": m.cam_quat[cid].copy(),
                "light_diffuse": m.light_diffuse.copy(), "light_dir": m.light_dir.copy(),
                "light_ambient": m.light_ambient.copy(), "head_ambient": np.array(m.vis.headlight.ambient)}

    def _write(self, m: Any, p: dict[str, np.ndarray]) -> None:
        """Model fields plus the derived data fields the renderer reads (cam_xpos / cam_xmat / light_xdir), written
        directly: no mj_forward, so the dynamics (qacc etc.) are untouched by a twin render."""
        cid = m.camera_name2id(AGENT)
        assert m.cam_bodyid[cid] == 0 and m.cam_mode[cid] == 0, "agentview must be a fixed world camera"
        d = self._sim().data
        m.cam_pos[cid] = p["cam_pos"]
        m.cam_quat[cid] = p["cam_quat"]
        d.cam_xpos[cid] = p["cam_pos"]
        d.cam_xmat[cid] = _quat_mat(p["cam_quat"]).reshape(-1)
        m.light_diffuse[:] = p["light_diffuse"]
        m.light_dir[:] = p["light_dir"]
        m.light_ambient[:] = p["light_ambient"]
        assert (m.light_bodyid == 0).all(), "lights must be world lights"
        d.light_xdir[:] = p["light_dir"]
        m.vis.headlight.ambient[:] = p["head_ambient"]

    def _perturbed(self, orig: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        p = {k: v.copy() for k, v in orig.items()}
        if cam := self.spec.get("camera"):
            pos, q = orig["cam_pos"], orig["cam_quat"]
            fwd = _rot(q, np.array([0.0, 0.0, -1.0]))  # MuJoCo cameras look along their −z axis
            z_ref = self._objects_z()
            t = (z_ref - pos[2]) / fwd[2]
            pivot = pos + t * fwd
            rel = pos - pivot
            if (d := float(cam.get("dist", 1.0))) != 1.0:
                rel = rel * d
            if yaw := float(cam.get("yaw", 0.0)):
                r = _axis_quat(np.array([0.0, 0.0, 1.0]), yaw)
                rel, q = _rot(r, rel), _quat_mul(r, q)
            if pitch := float(cam.get("pitch", 0.0)):
                side = np.cross(np.array([0.0, 0.0, 1.0]), rel)  # horizontal axis ⟂ to the view
                r = _axis_quat(side, -pitch)
                rel, q = _rot(r, rel), _quat_mul(r, q)
            p["cam_pos"], p["cam_quat"] = pivot + rel, q / np.linalg.norm(q)
        if li := self.spec.get("light"):
            if "diffuse" in li:
                p["light_diffuse"] = orig["light_diffuse"] * float(li["diffuse"])
            if "color" in li:
                p["light_diffuse"] = p["light_diffuse"] * np.asarray(li["color"], dtype=float)[None]
            if "ambient" in li:
                p["light_ambient"] = np.full_like(orig["light_ambient"], float(li["ambient"]))
                p["head_ambient"] = np.full_like(orig["head_ambient"], float(li["ambient"]))
            if "dir" in li:
                d = np.asarray(li["dir"], dtype=float)
                p["light_dir"] = np.tile(d / np.linalg.norm(d), (orig["light_dir"].shape[0], 1))
        return p

    def _objects_z(self) -> float:
        sim = self._sim()
        m = sim.model
        zs = [sim.data.xpos[i][2] for i in range(m.nbody) if m.body(i).name.endswith("_1_main")
              or (m.body(i).name.endswith("_1") and "robot" not in m.body(i).name)]
        return float(np.median(zs)) if zs else 0.9

    def _ensure(self) -> None:
        """Apply the perturbed parameters to the current model (a hard reset builds a new one)."""
        m = self._sim().model
        if getattr(self, "_model_id", None) != id(m) or not hasattr(self, "orig"):
            self._model_id = id(m)
            self.orig = self._read(m)
            self.pert = self._perturbed(self.orig)
        if self.render_change:
            self._write(m, self.pert)

    # -- observations
    def _noise(self, raw: dict[str, Any]) -> dict[str, Any]:
        sig = float(self.spec.get("noise", {}).get("gaussian", 0.0))
        if sig > 0:
            raw = dict(raw)
            im = raw[AGENT_IMG].astype(np.float32) + self.rng.normal(0.0, sig, raw[AGENT_IMG].shape)
            raw[AGENT_IMG] = np.clip(np.round(im), 0, 255).astype(np.uint8)
        return raw

    def _format_wrapped(self, raw_obs: dict[str, Any]) -> dict[str, Any]:
        self.last_raw = raw_obs
        return self._fmt(self._noise(raw_obs))

    def twin_clean_obs(self) -> dict[str, Any]:
        """The last observation with its camera images as rendered unperturbed at the same moment, no noise."""
        assert self.last_raw is not None
        raw = dict(self.last_raw)
        for name in self.CAMS:
            if name in raw:
                assert name in self.clean, f"no clean render of {name}"
                raw[name] = self.clean[name]
        return self._fmt(raw)


def maybe_perturb(env: Any) -> Any:
    raw = os.environ.get("SC_PERTURB")
    if raw:
        Perturber(env, json.loads(raw))
    return env
