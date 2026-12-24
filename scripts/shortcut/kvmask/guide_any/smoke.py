"""Mechanics check of the model-agnostic guidance on a real checkpoint (one synthetic LIBERO-like observation,
fixed noise): python smoke.py --ckpt HuggingFaceVLA/smolvla_libero [--device cuda]

Checks (printed, non-zero exit on failure):
  1. a w = 0 term leaves the chunk unchanged (the guided loop itself is neutral);
  2. regions: every site has labelled, disjoint context columns; recorded mass per site is in (0, 1];
  3. masking every region at every site with w = −1 gives a different chunk (the mask reaches the attention);
  4. a thresh term (θ 0.05, w 2) selects cells, and prints which (site, region) cells it picked.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # scripts/shortcut
sys.path.insert(0, str(HERE.parents[1] / "serve"))
sys.path.insert(0, str(HERE.parent))  # kvmask

from engine import load_any  # noqa: E402
from guide_any import attach_any  # noqa: E402

from lerobot.utils.constants import OBS_STATE  # noqa: E402


def batch_for(policy: torch.nn.Module, pre, instruction: str, state_dim: int = 8) -> dict:
    rng = np.random.default_rng(0)
    feats = list((policy.config.image_features or {}).keys())
    if type(pre).__name__ == "RenamePre":  # other_models.loaders: LIBERO wire keys, renamed to wrist_image inside
        feats = ["observation.images.image", "observation.images.image2"]
    b = {}
    for k in feats:
        img = rng.integers(0, 255, (1, 3, 256, 256)).astype(np.float32) / 255
        img = torch.nn.functional.avg_pool2d(torch.from_numpy(img), 9, 1, 4)  # smooth, image-like
        b[k] = img
    b[OBS_STATE] = torch.zeros(1, state_dim)
    b["task"] = [instruction]
    return pre(b)


def run(policy, batch, noise):
    with torch.inference_mode():
        policy.reset()
        return policy.predict_action_chunk(batch, noise=noise).float().cpu()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--suite", default="libero_object")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--instruction", default="pick up the alphabet soup and place it in the basket")
    a = ap.parse_args()
    if a.ckpt in ("molmoact2:libero", "groot:libero"):  # official HF weights via other_models/loaders.py
        sys.path.insert(0, str(HERE.parents[1] / "other_models"))
        import loaders

        policy, pre, *_rest, meta = loaders.load(a.ckpt, a.suite, 5, a.device)

        class _L:
            pass

        loaded = _L()
        loaded.policy, loaded.pre, loaded.policy_type = policy, pre, meta["policy_type"]
    else:
        loaded = load_any(a.ckpt, None, a.suite, 5, a.device)
    policy, pre = loaded.policy, loaded.pre
    batch = batch_for(policy, pre, a.instruction)
    torch.manual_seed(0)
    cfg = policy.config
    shape = (1, int(getattr(cfg, "chunk_size", 16)), int(getattr(cfg, "max_action_dim", 32)))
    if loaded.policy_type == "groot":
        m = policy._groot_model.action_head
        shape = (1, int(m.config.action_horizon), int(m.action_dim))
    elif loaded.policy_type == "molmoact2":
        shape = (1, int(policy._generation_action_horizon()), int(policy._backbone().config.max_action_dim))
    noise = torch.randn(shape, device=a.device)
    ok = True
    base = run(policy, batch, noise)
    print(f"[smoke] {a.ckpt} ({loaded.policy_type}) chunk {tuple(base.shape)}")

    eng = attach_any(policy, {"terms": [{"topk": 4, "w": 0.0}]})
    zero = run(policy, batch, noise)
    d0 = float((zero - base).abs().max())
    print(f"[1] w=0 term: max |Δ| = {d0:.2e}  sites {len(eng.sites)}  guided_steps {eng.stats['guided_steps']}")
    ok &= d0 < 1e-4 and eng.stats["guided_steps"] > 0
    for s in eng.sites:
        regs = eng.regs.get(s, {})
        cover = torch.stack(list(regs.values())).int().sum(0) if regs else None
        msum = float(eng.mass[s].sum(-1).max()) if s in eng.mass else float("nan")
        if s == eng.sites[0] or s == eng.sites[-1]:
            print(f"[2] site {s}: regions { {r: int(v.sum()) for r, v in regs.items()} }  mass on context {msum:.3f}")
        ok &= bool(regs) and int(cover.max()) <= 1 and 0 < msum <= 1.0001
    eng.detach()

    regions = sorted({r for s in eng.sites for r in eng.regs.get(s, {})})
    eng = attach_any(policy, {"terms": [{"mask": [{"region": r, "sites": eng.sites} for r in regions], "w": -1.0}]})
    allm = run(policy, batch, noise)
    d3 = float((allm - base).abs().max())
    print(f"[3] all context masked (w=-1): max |Δ| = {d3:.3f}")
    ok &= d3 > 1e-3
    eng.detach()

    eng = attach_any(policy, {"terms": [{"cum": 0.3, "w": 2.0}]})  # top cells holding 30 % of the influence
    g = run(policy, batch, noise)
    sel = sorted(((k[4:], v) for k, v in eng.stats.items() if k.startswith("sel_")), key=lambda x: -x[1])
    print(f"[4] cum 0.3 w=2: share_max/step {eng.stats['share_max'] / max(1, eng.stats['thresh_samples']):.3f} max |Δ| = {float((g - base).abs().max()):.3f}  cells/step "
          f"{eng.stats['thresh_cells'] / max(1, eng.stats['thresh_samples']):.2f}  top {sel[:8]}")
    ok &= eng.stats["thresh_cells"] > 0
    eng.detach()
    print("[smoke] PASS" if ok else "[smoke] FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
