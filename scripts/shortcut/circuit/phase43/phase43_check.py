"""T105 checks of the new patch_hooks options (text_nb / bos, rotate_kv, alt_map resample, edges) on one recorded
policy call of the official pi05_libero (fixed noise), CPU by default.

Exact (must be bit-identical; the edge attention reuses eager per row group, T105):
  split_eq       kv text_nb + kv bos (same-count source)                     == kv text
  split_ne       kv text_nb + kv bos (other-count source, every layer)       == kv text
  rot_identity   rotate_kv with Q = I (monkeypatched), kv all × all          == B_EQ
  rot_c0         rotate_kv, coef 0                                            == A
  alt_eq         alt_map {A: [B_EQ]}, kv src alt all × all                    == B_EQ
  alt_ne         alt_map {A: [B_NE]}, kv src alt text + img                   == B_NE
  alt_mix        source B_NE for img, alt B_NE for text                       == B_NE
  edges_empty    edges with no layers, kv all × all (B_EQ)                    == B_EQ
  eager_edge     edges at a layer whose queries match no position (cam3, empty) == B_EQ  (edge path, nothing frozen)
Also exact (identical inputs to eager by induction over layers):
  edges_self     source = A, edges img←text + cam2←cam1 at every layer, kv all          ≈ A
  edge_img_text  source B_NE, img←text frozen at every layer, kv img all                ≈ A  (images never see B)
  edge_wrist     source B_NE, cam2←text + cam2←cam1 at every layer, kv cam2 all         ≈ A
Partial (printed): rotate_kv img, edge img←text L4-7, W←A / W←T.
Usage: python phase43_check.py --wire <npz> [--device cpu]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (str(HERE.parent), str(HERE.parent.parent), str(HERE.parent.parent / "sae")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

A = "put the bowl on the stove"
B_EQ = "put the bowl on the plate"
B_NE = "put the bowl on top of the cabinet"
WIRE = ("/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase30/baseline/ga7b9/wire/libero_goal/task07/"
        "custom_ga7b9_init03.npz")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wire", default=WIRE)
    ap.add_argument("--call", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.device == "cuda":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    import numpy as np
    import torch

    import patch_hooks as ph
    from common import load_policy

    policy, pre, *_ = load_policy("pi05", "openpi:pi05_libero", "libero_goal", 5, a.device)
    d = np.load(a.wire)
    c = a.call
    img = torch.from_numpy(d["image"][c]).permute(2, 0, 1).float().div(255)
    img2 = torch.from_numpy(d["image2"][c]).permute(2, 0, 1).float().div(255)
    state = torch.from_numpy(d["state"][c]).float()
    g = torch.Generator().manual_seed(0)
    noise = torch.randn(1, policy.model.config.chunk_size, policy.model.config.max_action_dim, generator=g)
    noise = noise.to(a.device)

    def act(sent: str, spec: dict | None = None) -> torch.Tensor:
        ob = pre({"observation.images.image": img[None], "observation.images.image2": img2[None],
                  "observation.state": state[None], "task": [sent]})
        if spec is not None:
            ph.attach_patch(policy, spec)
        try:
            with torch.inference_mode():
                return policy.predict_action_chunk(ob, noise=noise.clone())[0, :, :7].float().cpu()
        finally:
            if spec is not None:
                ph.detach_patch(policy)

    L = list(range(18))
    ref = {"A": act(A), "B_EQ": act(B_EQ), "B_NE": act(B_NE)}
    ph.CALL_STATE.update(step=40, grasped=False, init=3)
    kv_text = {"source_map": {A: B_NE}, "kv": [{"layers": L, "region": "text"}]}
    ref["text_NE"] = act(A, kv_text)
    ref["text_EQ"] = act(A, {"source_map": {A: B_EQ}, "kv": [{"layers": L, "region": "text"}]})
    split = [{"layers": L, "region": "text_nb"}, {"layers": L, "region": "bos"}]
    exact = {
        "split_eq": ({"source_map": {A: B_EQ}, "kv": split}, "text_EQ"),
        "split_ne": ({"source_map": {A: B_NE}, "kv": split}, "text_NE"),
        "rot_c0": ({"source_map": {A: B_EQ}, "kv": [{"layers": L, "region": "all", "rotate_kv": 3, "coef": 0.0}]},
                   "A"),
        "alt_eq": ({"source_map": {A: B_NE}, "alt_map": {A: [B_EQ]},
                    "kv": [{"layers": L, "region": "all", "src": "alt"}]}, "B_EQ"),
        "alt_ne": ({"source_map": {A: B_EQ}, "alt_map": {A: [B_NE]},
                    "kv": [{"layers": L, "region": "text", "src": "alt"},
                           {"layers": L, "region": "img", "src": "alt"}]}, "B_NE"),
        "alt_mix": ({"source_map": {A: B_NE}, "alt_map": {A: [B_NE]},
                     "kv": [{"layers": L, "region": "img"}, {"layers": L, "region": "text", "src": "alt"}]}, "B_NE"),
        "edges_empty": ({"source_map": {A: B_EQ}, "edges": [{"q": "img", "k": "text", "layers": []}],
                         "kv": [{"layers": L, "region": "all"}]}, "B_EQ"),
        "eager_edge": ({"source_map": {A: B_EQ}, "edges": [{"q": "cam3", "k": "text", "layers": L}],
                        "kv": [{"layers": L, "region": "all"}]}, "B_EQ"),
    }
    rows = []
    for name, (spec, want) in exact.items():
        x = act(A, spec)
        diff = float((x - ref[want]).abs().max())
        rows.append(dict(check=name, want=want, max_abs=diff, kind="exact"))
        print(f"{name:14s} == {want:8s} max|Δ| {diff:.3g}", flush=True)
    orig_rot = ph._rotation
    ph._rotation = lambda seed, layer, dim: torch.eye(dim)
    try:
        x = act(A, {"source_map": {A: B_EQ}, "kv": [{"layers": L, "region": "all", "rotate_kv": 3}]})
    finally:
        ph._rotation = orig_rot
    diff = float((x - ref["B_EQ"]).abs().max())
    rows.append(dict(check="rot_identity", want="B_EQ", max_abs=diff, kind="exact"))
    print(f"{'rot_identity':14s} == B_EQ     max|Δ| {diff:.3g}", flush=True)

    scale = float((ref["B_NE"] - ref["A"]).abs().max())
    approx = {
        "edges_self": ({"source_map": {A: A}, "edges": [{"q": "img", "k": "text", "layers": L},
                                                        {"q": "cam2", "k": "cam1", "layers": L}],
                        "kv": [{"layers": L, "region": "all"}]}, "A"),
        "edge_img_text": ({"source_map": {A: B_NE}, "edges": [{"q": "img", "k": "text", "layers": L}],
                           "kv": [{"layers": L, "region": "img"}]}, "A"),
        "edge_wrist": ({"source_map": {A: B_NE}, "edges": [{"q": "cam2", "k": "text", "layers": L},
                                                           {"q": "cam2", "k": "cam1", "layers": L}],
                        "kv": [{"layers": L, "region": "cam2"}]}, "A"),
    }
    for name, (spec, want) in approx.items():
        x = act(A, spec)
        diff = float((x - ref[want]).abs().max())
        rows.append(dict(check=name, want=want, max_abs=diff, rel=diff / scale, kind="exact"))
        print(f"{name:14s} ≈ {want:8s} max|Δ| {diff:.3g} ({diff / scale:.2e} of max|B_NE − A|)", flush=True)

    ax = ref["B_NE"] - ref["A"]
    for name, spec in {
        "kv_img": {"source_map": {A: B_NE}, "kv": [{"layers": L, "region": "img"}]},
        "rot_img": {"source_map": {A: B_NE}, "kv": [{"layers": L, "region": "img", "rotate_kv": 1}]},
        "edge_img_text_L4-7": {"source_map": {A: B_NE}, "edges": [{"q": "img", "k": "text", "layers": [4, 5, 6, 7]}],
                               "kv": [{"layers": L, "region": "img"}]},
        "kv_cam2": {"source_map": {A: B_NE}, "kv": [{"layers": L, "region": "cam2"}]},
        "W<-A": {"source_map": {A: B_NE}, "edges": [{"q": "cam2", "k": "cam1", "layers": L}],
                 "kv": [{"layers": L, "region": "cam2"}]},
        "W<-T": {"source_map": {A: B_NE}, "edges": [{"q": "cam2", "k": "text", "layers": L}],
                 "kv": [{"layers": L, "region": "cam2"}]},
        "nec_resample_img": {"source_map": {A: B_NE}, "alt_map": {A: [B_EQ]},
                             "kv": [{"layers": L, "region": "text"}, {"layers": L, "region": "img", "src": "alt"}]},
    }.items():
        x = act(A, spec)
        proj = float(((x - ref["A"]) * ax).sum() / (ax * ax).sum())
        print(f"{name:20s} proj on B_NE−A {proj:.3f}", flush=True)
        rows.append(dict(check=name, want="between", proj=proj, kind="partial"))
    ok = all(r["max_abs"] == 0.0 for r in rows if r["kind"] == "exact")
    print("ALL EXACT CHECKS BIT-IDENTICAL" if ok else "SOME EXACT CHECKS DIFFER", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
