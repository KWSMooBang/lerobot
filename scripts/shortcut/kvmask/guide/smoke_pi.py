"""Mechanics check of kvmask/guide_hooks.py (π0 / π0.5 guidance) on a real checkpoint: one synthetic LIBERO-like
observation, fixed noise.  python smoke_pi.py --ckpt lerobot/pi0_libero [--device cuda]

  1. a w = 0 mask term leaves the chunk unchanged;
  2. a selection term (default cum 0.2 ≈ π0.5 th05; --sel thresh --sel-value 0.05), w 2, records mass and selects cells (prints the chosen (region, layer) cells);
  3. masking the text region at every layer with w = −1 changes the chunk;
  4. CAG (ω 1.5) runs and changes the chunk.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # scripts/shortcut
sys.path.insert(0, str(HERE.parents[1] / "serve"))
sys.path.insert(0, str(HERE.parent))  # kvmask
sys.path.insert(0, str(HERE.parent / "guide_any"))

import guide_hooks  # noqa: E402
from engine import load_any  # noqa: E402
from smoke import batch_for, run  # noqa: E402  (guide_any/smoke.py)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--suite", default="libero_object")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sel", default="cum", choices=["thresh", "cum", "topk"])
    ap.add_argument("--sel-value", type=float, default=0.2)
    ap.add_argument("--instruction", default="pick up the alphabet soup and place it in the basket")
    a = ap.parse_args()
    loaded = load_any(a.ckpt, None, a.suite, 5, a.device)
    policy, pre = loaded.policy, loaded.pre
    batch = batch_for(policy, pre, a.instruction)
    cfg = policy.config
    torch.manual_seed(0)
    noise = torch.randn((1, int(cfg.chunk_size), int(cfg.max_action_dim)), device=a.device)
    base = run(policy, batch, noise)
    print(f"[smoke] {a.ckpt} ({loaded.policy_type}) chunk {tuple(base.shape)}")
    ok = True

    def guided(spec: dict) -> tuple[torch.Tensor, dict]:
        g = guide_hooks.attach_guide(policy, spec)
        out = run(policy, batch, noise)
        policy._guide_detach()
        return out, g["stats"]

    z, s = guided({"terms": [{"mask": [{"region": "text", "layers": list(range(guide_hooks.N_LAYERS))}], "w": 0.0}]})
    d = float((z - base).abs().max())
    print(f"[1] w=0 term: max |Δ| = {d:.2e}  guided_terms {s['guided_terms']}")
    ok &= d < 1e-4 and s["guided_terms"] > 0

    t, s = guided({"terms": [{a.sel: a.sel_value, "w": 2.0}]})
    cells = {k: v for k, v in s.items() if k.startswith("sel") and v}
    print(f"    thresh_samples {s['thresh_samples']}  cells/step {s['thresh_cells'] / max(s['thresh_samples'], 1):.2f}  "
          f"mean top-cell share {s['thresh_share_max'] / max(s['thresh_samples'], 1):.3f}")
    d = float((t - base).abs().max())
    print(f"[2] {a.sel} {a.sel_value} w=2: max |Δ| = {d:.3f}")
    print(f"    cells {json.dumps(cells)[:600]}")
    ok &= d > 1e-4

    m, s = guided({"terms": [{"mask": [{"region": "text", "layers": list(range(guide_hooks.N_LAYERS))}], "w": -1.0}]})
    d = float((m - base).abs().max())
    print(f"[3] text masked at all layers (w=-1): max |Δ| = {d:.3f}")
    ok &= d > 1e-3

    c, s = guided({"cag": {"omega": 1.5}})
    d = float((c - base).abs().max())
    print(f"[4] CAG ω 1.5: max |Δ| = {d:.3f}  cag_calls {s.get('cag_calls')}")
    ok &= d > 1e-3 and s.get("cag_calls", 0) > 0
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
