"""Inference engine of the policy server: policy loading, per-episode noise, action queues, batching.

exec modes (recorded by clients in run identities; T004 rule: never pair across them):
  single     one row per policy call. Before each call the episode's own global-RNG state (torch.manual_seed
             (episode_seed) at reset) is restored, so a chunk equals what run_eval.py's in-process loop draws
             for the same episode, bit for bit, whatever other episodes the server interleaves.
  batched-N  requests of several episodes (clients) are stacked into one call padded to N rows (row 0
             copies), noise from a per-episode torch.Generator (parallel/bundle.py, same as T004 batched-N).
  step       (stateful policies: observation history, temporal ensembling, memory, relative-action anchor)
             policy.select_action per env step, one live episode at a time; clients must send `step: true`.
"""

from __future__ import annotations

import inspect
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

SHORTCUT = Path(__file__).resolve().parents[1]
sys.path[:0] = [p for p in (str(SHORTCUT), str(SHORTCUT / "parallel")) if p not in sys.path]

from bench.core.protocol import (  # noqa: E402
    ACTION_DIM,
    IMAGE_SLOTS,
    ORIENT_UPRIGHT,
    PROTOCOL_VERSION,
    STATE_DIM,
    ProtocolError,
    validate_obs,
)

from lerobot.utils.constants import ACTION, OBS_STATE  # noqa: E402

LIBERO_IMAGE_MAP = {"image": "observation.images.image", "image2": "observation.images.image2"}
OTHER_MODELS = ("groot:", "molmoact2:")  # official HF LIBERO weights via other_models/loaders.py (per-suite GR00T)
PI_TOKENIZER_TYPES = ("pi0", "pi05", "pi0_fast")  # gated paligemma tokenizer → common.load_policy fallback


@dataclass
class Episode:
    seed: int
    instruction: str
    queue: deque = field(default_factory=deque)
    rng: tuple[torch.Tensor, torch.Tensor | None] | None = None  # single: (cpu, cuda) global RNG state
    gen: torch.Generator | None = None  # batched: per-episode generator
    calls: int = 0
    grasped: bool = False  # an earlier served chunk held a gripper-close command (action[6] > 0)
    last_grip: float = -1.0  # gripper command of the last executed action (+1 close, -1 open; start open)
    cam1_kv: Any = None  # guide spec "cam1_src": this episode's stored cam1 keys / values (per layer)
    dump: list = field(default_factory=list)  # SC_OBS_DUMP: (query index, wire obs) up to the first-close query
    first_close_q: int = -1  # SC_OBS_DUMP: index of the query whose chunk held the first gripper close


@dataclass
class Loaded:
    policy: Any
    pre: Any
    post: Any
    env_post: Any
    inf_meta: dict[str, Any]
    policy_type: str


def register_plugins() -> list[str]:
    """Policy types from out-of-tree plugins: installed `lerobot_policy_*` distributions (lerobot's discovery)
    and the repo's scripts/shortcut/policies/lerobot_policy_* from source (sc-train's way, so a checkpoint
    trained by sc-train loads here without `pip install -e`; `uv sync` removes such installs)."""
    import lerobot.policies  # noqa: F401  (registers config types)
    from lerobot.utils.import_utils import register_third_party_plugins

    register_third_party_plugins()
    train_dir = str(Path(__file__).resolve().parents[1] / "train")
    if train_dir not in sys.path:
        sys.path.insert(0, train_dir)
    from sc_plugins import register_local_plugins

    return register_local_plugins()


def check_action_space(cfg: Any) -> None:
    """The protocol carries 7-d LIBERO actions (delta eef pose + gripper); a policy trained on other actions
    would be fed to the env silently wrong."""
    feats = getattr(cfg, "output_features", None) or {}
    act = feats.get(ACTION)
    shape = tuple(getattr(act, "shape", ()) or ())
    if shape and shape[-1] != ACTION_DIM:
        raise SystemExit(
            f"policy {cfg.type}: action feature shape {shape}, the LIBERO protocol needs {ACTION_DIM}-d actions"
        )


def auto_libero_adapter(ckpt: str) -> str | None:
    """LIBERO finetune whose config + processors a non-LIBERO checkpoint of the same type needs
    (pi05_base → pi05lib); None when the checkpoint already has the LIBERO input keys."""
    if ckpt.startswith(("openpi:", *OTHER_MODELS)):  # official LIBERO checkpoints with their own inputs / outputs
        return None
    from common import POLICY_CKPT, needs_libero_adapter

    from lerobot.configs.policies import PreTrainedConfig

    register_plugins()

    ptype = PreTrainedConfig.from_pretrained(ckpt).type
    return POLICY_CKPT[ptype] if ptype in POLICY_CKPT and needs_libero_adapter(ckpt) else None


def stateful_reason(policy: Any, pre: Any) -> str | None:
    cfg = policy.config
    if int(getattr(cfg, "n_obs_steps", 1) or 1) > 1:
        return f"n_obs_steps={cfg.n_obs_steps}"
    if getattr(cfg, "temporal_ensemble_coeff", None) is not None:
        return "temporal ensembling"
    if getattr(cfg, "use_visual_memory", None) or getattr(cfg, "use_proprioceptive_memory", None):
        return "memory"
    if any(
        type(s).__name__ == "RelativeActionsProcessorStep" and getattr(s, "enabled", False)
        for s in getattr(pre, "steps", ())
    ):
        return "relative-action anchor"
    return None


def load_any(ckpt: str, adapter: str | None, suite: str, n_action_steps: int, device: str) -> Loaded:
    """Any lerobot checkpoint (hub id or local pretrained_model dir; out-of-tree plugins via
    register_third_party_plugins). pi0-family goes through common.load_policy (LIBERO adapter, local
    PaliGemma tokenizer); others: make_policy + their saved pre/post processors."""
    from common import load_policy

    import lerobot.policies  # noqa: F401  (registers config types)
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
    from lerobot.envs.factory import make_env_pre_post_processors
    from lerobot.policies import make_policy, make_pre_post_processors

    register_plugins()
    if ckpt.startswith("openpi:"):  # openpi's official checkpoint (common.load_policy → libero_ckpt/openpi_libero)
        ptype = "pi0" if ckpt.startswith("openpi:pi0_") else "pi05"
        policy, pre, post, _env_pre, env_post, _tok, meta = load_policy(
            ptype, ckpt, suite, n_action_steps, device
        )
        return Loaded(policy, pre, post, env_post, meta, ptype)
    if ckpt.startswith(OTHER_MODELS):  # groot:libero (weights of `suite`), molmoact2:libero
        sys.path.insert(0, str(SHORTCUT / "other_models"))
        import loaders

        policy, pre, post, _env_pre, env_post, _tok, meta = loaders.load(ckpt, suite, n_action_steps, device)
        if spec := os.environ.get("SC_GUIDE"):  # model-agnostic KV-masking guidance (kvmask/guide_any)
            sys.path.insert(0, str(SHORTCUT / "kvmask"))
            from guide_any import guide_any_from_env

            meta.update(guide_any_from_env(policy, spec))
        meta["suite_weights"] = suite
        return Loaded(policy, pre, post, env_post, meta, meta["policy_type"])
    ptype = PreTrainedConfig.from_pretrained(adapter or ckpt).type
    if ptype in PI_TOKENIZER_TYPES or adapter:
        policy, pre, post, _env_pre, env_post, _tok, meta = load_policy(
            ptype, ckpt, suite, n_action_steps, device, libero_adapter=adapter
        )
        return Loaded(policy, pre, post, env_post, meta, ptype)
    cfg = PreTrainedConfig.from_pretrained(ckpt)
    check_action_space(cfg)
    cfg.pretrained_path = Path(ckpt)
    cfg.device = device
    chunk = getattr(cfg, "chunk_size", None)
    if chunk and n_action_steps > int(chunk):
        raise SystemExit(f"--n-action-steps {n_action_steps} > chunk_size {chunk} of {ckpt}")
    if hasattr(cfg, "n_action_steps"):
        cfg.n_action_steps = n_action_steps
    env_cfg = LiberoEnvConfig(task=suite)
    policy = make_policy(cfg=cfg, env_cfg=env_cfg, pretrained_path=ckpt)
    policy.eval()
    guide_meta: dict[str, Any] = {}
    if spec := os.environ.get("SC_GUIDE"):  # model-agnostic KV-masking guidance (kvmask/guide_any)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kvmask"))
        from guide_any import guide_any_from_env

        guide_meta = guide_any_from_env(policy, spec)
    pre, post = make_pre_post_processors(
        policy_cfg=cfg, pretrained_path=ckpt, preprocessor_overrides={"device_processor": {"device": device}}
    )
    _env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=cfg)
    meta = {
        "policy_type": cfg.type,
        "chunk_size": getattr(cfg, "chunk_size", None),
        "n_action_steps_stored": getattr(cfg, "n_action_steps", None),
        "n_action_steps": n_action_steps,
        "dtype": getattr(cfg, "dtype", None),
        "temporal_ensembling": getattr(cfg, "temporal_ensemble_coeff", None) is not None,
        "env_observation_hw": [env_cfg.observation_height, env_cfg.observation_width],
        "control_mode": env_cfg.control_mode,
        "libero_adapter": None,
        **guide_meta,
    }
    return Loaded(policy, pre, post, env_post, meta, cfg.type)


def load_mock(ckpt: str, n_action_steps: int) -> Loaded:
    """CPU fake (parallel/mock_backend.py) that reads the wire state instead of robot_state."""
    from mock_backend import load_mock_policy

    policy, pre, post, _ep, env_post, _tok, meta = load_mock_policy(ckpt, n_action_steps)
    inner = policy.predict_action_chunk

    def predict(batch: dict[str, Any], *, noise: torch.Tensor | None = None) -> torch.Tensor:
        st = batch[OBS_STATE].to(torch.float64)
        return inner({**batch, "observation.robot_state": {"eef": {"pos": st[:, :3]}}}, noise=noise)

    policy.predict_action_chunk = predict
    return Loaded(policy, pre, post, env_post, meta, "mock")


class Engine:
    def __init__(
        self,
        loaded: Loaded,
        device: str,
        n_action_steps: int,
        batch: int,
        info: dict[str, Any],
        image_map: dict[str, str] | None = None,
    ):
        self.l = loaded
        self.device = device
        self.n = n_action_steps
        self.batch = max(1, batch)
        self.image_map = image_map or dict(LIBERO_IMAGE_MAP)
        self.episodes: dict[str, Episode] = {}
        # SC_OBS_DUMP=<dir>: batched mode saves each episode's wire observations (t = 0 ... the query whose chunk issued
        # the first gripper close; cap 12: t = 0, the first-close query, the one before it, the rest evenly spaced) to
        # <dir>/<seed>.npz when the episode ends (offline analysis frames = exactly what the policy was queried with)
        self.obs_dump = os.environ.get("SC_OBS_DUMP")
        policy, pre = loaded.policy, loaded.pre
        cfg = policy.config
        self.stateful = stateful_reason(policy, pre)
        self.takes_noise = "noise" in inspect.signature(policy.predict_action_chunk).parameters
        self.cuda = device.startswith("cuda") and torch.cuda.is_available()
        if self.stateful:
            if self.batch > 1:
                raise SystemExit(f"--batch {self.batch}: policy is stateful ({self.stateful}); use --batch 1")
            self.exec_mode = "step"
        elif self.batch > 1:
            if not self.takes_noise:
                raise SystemExit("--batch > 1 needs predict_action_chunk(noise=...) for per-episode noise")
            self.exec_mode = f"batched-{self.batch}"
        else:
            self.exec_mode = "single"
        if self.batch > 1:
            from bundle import PolicyBundle

            self.bundle = PolicyBundle(
                policy, pre, loaded.post, None, loaded.env_post, loaded.inf_meta, device, n_action_steps
            )
        feats = list((getattr(cfg, "image_features", None) or {}).keys())
        if type(pre).__name__ == "RenamePre":  # other_models.loaders: takes the LIBERO keys, renames image2 inside
            feats = list(LIBERO_IMAGE_MAP.values())
        missing = [k for k in self.image_map.values() if feats and k not in feats]
        if missing:
            raise SystemExit(f"policy image features {feats} lack {missing}; pass --image-map")
        self.hello = {
            "protocol_version": PROTOCOL_VERSION,
            "policy_type": loaded.policy_type,
            "exec_mode": self.exec_mode,
            "requires_step": bool(self.stateful),
            "action_dim": ACTION_DIM,
            "state_dim": STATE_DIM,
            "chunk_size": int(getattr(cfg, "chunk_size", 0) or 0) or None,
            "n_action_steps": self.n,
            "image_keys": {slot: self.image_map[slot] for slot in IMAGE_SLOTS},
            "policy_image_features": feats,
            "image_orientation": ORIENT_UPRIGHT,
            "image_hw": list(loaded.inf_meta.get("env_observation_hw") or [256, 256]),
            "control_mode": loaded.inf_meta.get("control_mode", "relative"),
            "inference": loaded.inf_meta,
            **info,
        }

    # ------------------------------------------------------------ episodes

    def reset(self, eid: str, seed: int, instruction: str) -> None:
        ep = Episode(int(seed), instruction)
        if self.exec_mode == "step":
            from lerobot.processor.relative_action_processor import bind_relative_anchor

            self.episodes.clear()  # one live episode
            self.l.policy.reset()
            self.l.pre.reset()
            self.l.post.reset()
            bind_relative_anchor(self.l.policy, self.l.pre)
            torch.manual_seed(ep.seed)
        elif self.exec_mode == "single":
            torch.manual_seed(ep.seed)
            ep.rng = (torch.get_rng_state(), torch.cuda.get_rng_state() if self.cuda else None)
        else:
            ep.gen = self.bundle.generator(ep.seed)
        self.episodes[eid] = ep

    def end(self, eid: str) -> None:
        ep = self.episodes.pop(eid, None)
        if ep is not None and self.obs_dump and ep.dump:
            self._write_dump(ep)

    def _write_dump(self, ep: Episode) -> None:
        q = [d[0] for d in ep.dump]
        if len(q) <= 12:
            keep = set(q)
        else:
            mid = q[1:-2]
            keep = {q[0], q[-2], q[-1]} | {mid[int(round(x))] for x in np.linspace(0, len(mid) - 1, 9)}
        sel = [d for d in ep.dump if d[0] in keep]
        Path(self.obs_dump).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            Path(self.obs_dump) / f"{ep.seed}.npz", query=np.array([d[0] for d in sel]),
            t=np.array([d[0] * self.n for d in sel]), image=np.stack([d[1]["image"] for d in sel]),
            image2=np.stack([d[1]["image2"] for d in sel]), state=np.stack([d[1]["state"] for d in sel]),
            instruction=ep.instruction, seed=ep.seed, first_close_q=ep.first_close_q, n_queries=ep.calls)

    def episode(self, eid: str) -> Episode:
        ep = self.episodes.get(eid)
        if ep is None:
            raise ProtocolError(f"unknown episode {eid!r} (reset first)")
        return ep

    # ------------------------------------------------------------ inference

    def wire_batch(self, obs: list[dict[str, np.ndarray]], instructions: list[str]) -> dict[str, Any]:
        """Wire obs → the batch run_eval.py hands to the policy preprocessor (after preprocess_observation
        + LiberoProcessorStep): float32 [0, 1] CHW images, float32 state, task strings."""
        for o in obs:
            validate_obs(o)
        batch: dict[str, Any] = {}
        for slot, key in self.image_map.items():
            img = torch.from_numpy(np.stack([o[slot] for o in obs]))
            img = img.permute(0, 3, 1, 2).contiguous().type(torch.float32)
            img /= 255
            batch[key] = img
        batch[OBS_STATE] = torch.from_numpy(np.stack([o["state"] for o in obs]))
        batch["task"] = list(instructions)
        return batch

    def _post(self, chunk: torch.Tensor) -> np.ndarray:
        """(B, n, D) policy output → (B, n, 7) env actions, post-processed per step like select_action."""
        steps = [self.l.env_post({ACTION: self.l.post(chunk[:, k])})[ACTION] for k in range(chunk.shape[1])]
        return torch.stack([a.to("cpu") for a in steps], dim=1).numpy().astype(np.float32)

    def need_policy(self, eid: str, step: bool) -> bool:
        """False when a step request can be served from the episode's queue."""
        return not (step and self.episodes.get(eid) is not None and self.episode(eid).queue)

    def infer_one(self, eid: str, obs: dict[str, np.ndarray], instruction: str, step: bool) -> np.ndarray:
        """single / step modes."""
        ep = self.episode(eid)
        if self.exec_mode == "step":
            if not step:
                raise ProtocolError(f"policy is stateful ({self.stateful}): send infer with step=true")
            batch = self.l.pre(self.wire_batch([obs], [instruction]))
            with torch.inference_mode():
                a = self.l.policy.select_action(batch)
            out = self._post(a[:, None])[0]
            ep.calls += 1
            return out
        if step and ep.queue:
            return np.asarray([ep.queue.popleft()])
        assert ep.rng is not None
        torch.set_rng_state(ep.rng[0])
        if ep.rng[1] is not None:
            torch.cuda.set_rng_state(ep.rng[1])
        batch = self.l.pre(self.wire_batch([obs], [instruction]))
        with torch.inference_mode():
            chunk = self.l.policy.predict_action_chunk(batch)[:, : self.n]
        ep.rng = (torch.get_rng_state(), torch.cuda.get_rng_state() if self.cuda else None)
        ep.calls += 1
        return self._serve(ep, self._post(chunk)[0], step)

    def infer_batch(self, rows: list[tuple[str, dict[str, np.ndarray], str, bool]]) -> list[np.ndarray]:
        """batched mode: one padded call for rows from different episodes."""
        eps = [self.episode(eid) for eid, *_ in rows]
        obs = [o for _, o, _, _ in rows]
        instr = [i for _, _, i, _ in rows]
        noise = torch.cat([self.bundle.draw_noise(ep.gen) for ep in eps])
        k = self.batch - len(rows)
        if k > 0:
            obs += [obs[0]] * k
            instr += [instr[0]] * k
            noise = torch.cat([noise, noise[:1].expand(k, *noise.shape[1:])])
        batch = self.l.pre(self.wire_batch(obs, instr))
        gh = sys.modules.get("guide_hooks")  # KV-masking guide: per-row grasp phase for spec "phase"
        if gh is not None:
            gh.PHASE_ROWS["grasped"] = [ep.grasped for ep in eps]
            gh.PHASE_ROWS["gripopen"] = [ep.last_grip <= 0 for ep in eps]
        cam1 = gh.CAM1_ROWS.get("mode") if gh is not None and hasattr(gh, "CAM1_ROWS") else None
        if cam1 is not None:
            self._cam1_prepare(gh, cam1, eps, obs, instr, batch, noise)
            gh.CAM1_ROWS["src"] = [ep.cam1_kv for ep in eps] + [None] * k
        with torch.inference_mode():
            chunk = self.l.policy.predict_action_chunk(batch, noise=noise)[:, : self.n]
        if cam1 is not None:
            for i, ep in enumerate(eps):
                if ep.cam1_kv is None:  # frozen: the first query's own prefix (t = 0 observation)
                    ep.cam1_kv = gh.CAM1_ROWS["rec"][i]
            gh.CAM1_ROWS["src"] = gh.CAM1_ROWS["rec"] = None
        acts = self._post(chunk)
        out = []
        for i, (ep, (_, _, _, step)) in enumerate(zip(eps, rows, strict=True)):
            if self.obs_dump and ep.first_close_q < 0:
                ep.dump.append((ep.calls, {k: np.array(obs[i][k]) for k in ("image", "image2", "state")}))
                if bool((acts[i][..., 6] > 0).any()):
                    ep.first_close_q = ep.calls
            ep.grasped = ep.grasped or bool((acts[i][..., 6] > 0).any())
            ep.last_grip = float(acts[i][-1, 6])  # the whole chunk is executed before this episode queries again
            ep.calls += 1
            out.append(self._serve(ep, acts[i], step))
        return out

    def _cam1_prepare(self, gh: Any, mode: str, eps: list, obs: list, instr: list, batch: Any, noise: Any) -> None:
        """Guide spec "cam1_src": fill ep.cam1_kv from a record-only call (same batch shape, output discarded, no RNG
        draw). "selfrec" = the current observation every query (splice-path check, must equal base); "foreign" =
        the first observation of another block's (task, start) (npz from render_first_obs.py, keyed by the episode
        seed's task / start digits), once per episode; "frozen" needs no extra call."""
        if mode == "frozen":
            return
        need = [i for i, ep in enumerate(eps) if mode == "selfrec" or ep.cam1_kv is None]
        if not need:
            return
        if mode == "selfrec":
            rbatch = batch
        elif mode == "foreign":
            if getattr(self, "_cam1_obs", None) is None:
                z = np.load(gh.CAM1_ROWS["path"])
                self._cam1_obs = {k: z[k] for k in ("image", "image2", "state", "task_ids", "starts")}
            f = self._cam1_obs
            robs = list(obs)
            for i in need:
                t, s0 = (eps[i].seed // 100) % 100, eps[i].seed % 100
                ti = int(np.nonzero(f["task_ids"] == t)[0][0])
                si = int(np.nonzero(f["starts"] == s0)[0][0])
                robs[i] = {"image": f["image"][ti, si], "image2": f["image2"][ti, si], "state": f["state"][ti, si]}
            rbatch = self.l.pre(self.wire_batch(robs, instr))
        else:
            raise ValueError(f"cam1_src mode {mode!r}")
        gh.CAM1_ROWS["src"] = None
        with torch.inference_mode():
            self.l.policy.predict_action_chunk(rbatch, noise=noise.clone())
        for i in need:
            eps[i].cam1_kv = gh.CAM1_ROWS["rec"][i]
        gh.CAM1_ROWS["rec"] = None

    def serve_from_queue(self, eid: str) -> np.ndarray:
        ep = self.episode(eid)
        return np.asarray([ep.queue.popleft()])

    @staticmethod
    def _serve(ep: Episode, chunk: np.ndarray, step: bool) -> np.ndarray:
        if not step:
            ep.queue.clear()
            return chunk
        ep.queue = deque(chunk[1:])
        return chunk[:1]


def timed(fn: Any, *a: Any) -> tuple[Any, float]:
    tic = time.perf_counter()
    out = fn(*a)
    return out, 1000 * (time.perf_counter() - tic)
