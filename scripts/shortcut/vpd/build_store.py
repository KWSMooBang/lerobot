"""Build expert-only input stores (vpd_store.py) for config A: training pool, held-out LIBERO frames, T028 replays.

    scripts/shortcut/vpd/run_gpu.sh store_train .venv312/bin/python scripts/shortcut/vpd/build_store.py --set train
    ... --set heldout | goal_train | cand31_new | cand31_fallback | basket | l90_lscene

Inputs and (x_t, t) per set (PREREG addendum B):
  train / heldout   LIBERO dataset frames (train pool: train episodes, frame_index % --stride == 0; heldout: --n
                    seeded frames of the held-out episodes); clean action = ground-truth 50-step chunk; ε and t
                    fixed per (episode, frame) as in training (`pv.per_sample_noise_time`).
  replay sets       T028 replay observations (/outputs/VLA-shortcut-exps/rich_acts/manifest.csv; images, state,
                    instruction per policy call). Clean action = the policy's own 10-step chunk with the episode's
                    original noise (torch.manual_seed(seed), one N(0, I) draw per call on the GPU, as T028/T038),
                    dims 7–31 zeroed like padded training actions; ε = that same noise; t ~ π0.5's Beta(1.5, 1)
                    seeded by (episode, call).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import pi05_vpd as pv  # noqa: E402
import train as tr  # noqa: E402
import vpd_store as vs  # noqa: E402

from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE  # noqa: E402

ROOT = Path("/data0/woosung/datasets/VLA-shortcut-exps/vpd/stores")
MANIFEST = Path("/outputs/VLA-shortcut-exps/rich_acts/manifest.csv")
REPLAY_SETS = {
    "goal_train": lambda m: m[m.job == "ours-goal-custom-train10"],
    "cand31_new": lambda m: m[(m.job == "ours-goal-custom-cand31") & m.outcome.isin(["new", "new_byproduct"])],
    "cand31_fallback": lambda m: m[(m.job == "ours-goal-custom-cand31") & (m.outcome == "trained")],
    "basket": lambda m: m[m.condition.isin(["near", "opp", "far20", "far25"])],
    "l90_lscene": lambda m: m[(m.job == "ours-l90-custom-ctl10") & (m.condition == "lscene")],
}


def remap(p: str) -> str:
    return p.replace("/outputs/VLA-shortcut-exps/kubectl/", "/outputs/VLA-shortcut-exps/experiments/")


def _h(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "little") & (2**63 - 1)


def segments(tok: Any, obs: dict[str, Any]) -> np.ndarray:
    """Segment id per compacted prefix key: agentview 256, wrist 256, then the valid prompt tokens."""
    tokens, masks = obs[OBS_LANGUAGE_TOKENS].cpu(), obs[OBS_LANGUAGE_ATTENTION_MASK].bool().cpu()
    rows = []
    for b in range(tokens.shape[0]):
        ids = tokens[b][masks[b]].tolist()
        rows.append([0] * 256 + [1] * 256 + vs.lang_segments(tok, ids))
    P = max(len(r) for r in rows)
    out = np.full((len(rows), P), vs.PAD_SEG, np.int8)
    for b, r in enumerate(rows):
        out[b, : len(r)] = r
    return out


def encode(policy, stack, obs, noise, t, start):
    """StepCache → (ExpertCache, nvalid, joint-path target velocity)."""
    cache = pv.prepare(policy, stack, obs, noise, t, start)
    with torch.no_grad():
        vref = pv.run_layers(stack, cache, {}, use_checkpoint=False)
    ec, _idx, nv = pv.expert_cache_from(stack, cache)
    return ec, nv, vref


def build_dataset_set(a, policy, pre, stack, tok, start: int, out: Path) -> dict[str, Any]:
    cfg = policy.config
    ds = tr.build_dataset(cfg.chunk_size)
    train_idx, eval_idx = tr.split_indices(ds, 0.1, a.seed)
    fr = np.asarray(ds.hf_dataset.select_columns(["frame_index"]).to_pandas()["frame_index"])
    if a.set == "train":
        pick = [i for i in train_idx if fr[i] % a.stride == 0]
    else:
        pick = sorted(random.Random(a.seed + 11).sample(eval_idx, a.n))
    if a.limit:
        pick = pick[: a.limit]
    pick = pick[: len(pick) // a.batch * a.batch]  # the loader drops a last partial batch
    w = vs.StoreWriter(out, len(pick), stack.depth - start, start)
    pos = 0
    t0 = time.time()
    for batch in tr.loader(ds, pick, a.batch, a.workers, 0, shuffle=False):
        obs = pre(batch)
        ep, fi = batch["episode_index"].tolist(), batch["frame_index"].tolist()
        noise, t = pv.per_sample_noise_time(ep, fi, (cfg.chunk_size, cfg.max_action_dim), a.seed, cfg.time_sampling_beta_alpha,
                                            cfg.time_sampling_beta_beta, cfg.time_sampling_scale, cfg.time_sampling_offset)
        ec, nv, vref = encode(policy, stack, obs, noise.to(a.device), t.to(a.device), start)
        B = len(ep)
        meta = [{"set": a.set, "episode": ep[i], "frame": fi[i], "call": -1, "t": float(t[i]), "task": str(batch["task"][i]),
                 "instruction": str(batch["task"][i]), "outcome": "", "condition": ""} for i in range(B)]
        w.write(slice(pos, pos + B), ec, nv, segments(tok, obs), vref, meta)
        pos += B
        if (pos // B) % 50 == 0:
            print(f"[store] {a.set} {pos}/{len(pick)} {pos / (time.time() - t0):.1f} obs/s", flush=True)
    # the loader drops a last partial batch: shrink is not possible on memmaps, so require divisibility
    if pos != len(pick):
        raise SystemExit(f"{a.set}: wrote {pos} of {len(pick)} (pick a multiple of --batch)")
    return w, {"n": pos, "obs_per_s": pos / (time.time() - t0)}


def build_replay_set(a, policy, pre, stack, tok, start: int, out: Path) -> dict[str, Any]:
    from lerobot.utils.constants import ACTION

    cfg = policy.config
    man = pd.read_csv(MANIFEST)
    eps = REPLAY_SETS[a.set](man).sort_values("episode").reset_index(drop=True)
    if a.limit:
        eps = eps.head(a.limit)
    per = max(1, round(a.n / len(eps)))
    rng = random.Random(a.seed + 23)
    plan = []  # (episode row, calls)
    for _, r in eps.iterrows():
        calls = sorted(rng.sample(range(int(r.n_calls)), min(per, int(r.n_calls))))
        plan.append((r, calls))
    n_total = sum(len(c) for _, c in plan)
    w = vs.StoreWriter(out, n_total, stack.depth - start, start)
    pos = 0
    t0 = time.time()
    model = policy.model
    for r, calls in plan:
        with np.load(remap(r.obs_path)) as z:
            d = {k: z[k] for k in z.files}
        C = len(d["t"])
        torch.manual_seed(int(d["seed"]))
        noise_all = torch.cat([model.sample_noise((1, cfg.chunk_size, cfg.max_action_dim), a.device) for _ in range(C)])
        idx = calls
        batch: dict[str, Any] = {}
        for slot, key in {"image": "observation.images.image", "image2": "observation.images.image2"}.items():
            batch[key] = torch.from_numpy(d[slot][idx]).permute(0, 3, 1, 2).contiguous().float() / 255
        batch[OBS_STATE] = torch.from_numpy(d["state"][idx])
        batch["task"] = [str(d["instruction"])] * len(idx)
        obs = pre(batch)
        noise = noise_all[idx]
        images, img_masks = policy._preprocess_images(obs)
        with torch.no_grad():
            chunk = model.sample_actions(images, img_masks, obs[OBS_LANGUAGE_TOKENS], obs[OBS_LANGUAGE_ATTENTION_MASK], noise=noise)
        chunk = chunk.float()
        chunk[..., stack.action_dim :] = 0
        obs[ACTION] = chunk[..., : stack.action_dim]
        t = torch.tensor([
            float(np.random.default_rng(_h(f"vpd-replay:{a.seed}:{r.episode}:{c}")).beta(cfg.time_sampling_beta_alpha, cfg.time_sampling_beta_beta))
            * cfg.time_sampling_scale + cfg.time_sampling_offset for c in idx
        ], device=a.device)
        ec, nv, vref = encode(policy, stack, obs, noise, t, start)
        B = len(idx)
        meta = [{"set": a.set, "episode": r.episode, "frame": int(d["t"][c]), "call": int(c), "t": float(t[i]), "task": r.task,
                 "instruction": str(d["instruction"]), "outcome": str(r.outcome), "condition": str(r.condition),
                 "success": int(r.success), "grasp_call": r.grasp_call} for i, c in enumerate(idx)]
        w.write(slice(pos, pos + B), ec, nv, segments(tok, obs), vref, meta)
        pos += B
    return w, {"n": pos, "episodes": len(eps), "calls_per_episode": per, "obs_per_s": pos / (time.time() - t0)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["train", "heldout", *REPLAY_SETS])
    ap.add_argument("--config", default="A")
    ap.add_argument("--stride", type=int, default=4, help="train pool: frame_index % stride == 0")
    ap.add_argument("--n", type=int, default=512, help="heldout frames / replay observations (approx.)")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N frames only")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args()
    layers = pv.parse_layers(pv.CONFIGS.get(a.config, a.config))
    if layers["vlm"]:
        raise SystemExit("expert-only stores need a config without VLM matrices")
    start = min(layers["ae"])
    out = Path(a.root) / f"{a.config}_{a.set}"
    if (out / "done").exists():
        print(f"[store] {out} exists, skip", flush=True)
        return
    policy, pre = tr.load_policy(a.device)
    stack = pv.JointStack.from_pi05(policy.model, policy.config.output_features["action"].shape[0])
    for p in policy.parameters():
        p.requires_grad_(False)  # the frozen target, as in training (see stage-0 freeze diagnostic)
    tok = vs.find_tokenizer(pre)
    t0 = time.time()
    if a.set in ("train", "heldout"):
        w, info = build_dataset_set(a, policy, pre, stack, tok, start, out)
    else:
        w, info = build_replay_set(a, policy, pre, stack, tok, start, out)
    info.update({"args": vars(a), "wall_s": time.time() - t0, "config": a.config})
    w.close(info)
    print(f"[store] {a.set}: {json.dumps(info, default=str)}", flush=True)


if __name__ == "__main__":
    main()
