"""T087 checks of the patch_hooks extensions on one recorded policy call (deployed sampler, fixed noise).

Every check compares action chunks that must be bit-identical:
  self       source = the given instruction, kv all layers × all              == A
  eq_kv_all  source of the same token count, kv all × all                     == B
  eq_resid0  same count, resid L0 at "word" (and at "instr")                  == B
  fw_resid0  same count, first word differs, resid L0 at "instr"             == B_FW
  ne_kv_all  source of another token count, kv all × all (source text mask)   == B
  ne_txt_img another count, kv text × all layers + kv img × all layers        == B
  steps_all  kv all × all with kv_steps = every denoising step                == B
  steps_none kv all × all with kv_steps = []                                  == A
  pin_all    resid L0 word + pin of every position and layer                  == A
  when_skip  kv all × all with "when" not matching CALL_STATE                 == A
  when_hit   kv all × all with "when" matching                                == B
  eq_attn_mlp_all  same count, resid L0 word + attn and mlp outputs at every layer × all   == B   (item 5)
  attn_mlp_pin     the same + pin of every position and layer                  == A
  self_attn_img    source = the given instruction, attn + mlp × every layer at img          == A
Usage: python phase26_check.py --wire <npz> --gpu 2   (or --device cpu)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE.parent), str(HERE.parent / "sae")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

A = "put the bowl on the stove"
B_EQ = "put the bowl on the plate"
B_NE = "put the bowl on top of the cabinet"
B_FW = "push the bowl on the stove"  # same count, first word differs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wire", required=True)
    ap.add_argument("--call", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    ap.add_argument("--checkpoint", default=None, help="T090: e.g. openpi:pi05_libero (default: pi05lib)")
    a = ap.parse_args()
    if a.device == "cuda":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    import numpy as np
    import torch

    import patch_hooks as ph
    from collect import resolve_model
    from common import load_policy

    if a.checkpoint:  # T090: e.g. openpi:pi05_libero (pi0 prompt format "{instruction}\n")
        policy, pre, *_ = load_policy("pi05", a.checkpoint, "libero_goal", 5, a.device)
    else:
        m = resolve_model("pi05lib", Path("/outputs/VLA-shortcut-exps"))
        policy, pre, *_ = load_policy("pi05", m["ckpt"], "libero_goal", 10, a.device, m["adapter"])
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
    allkv = [{"layers": L, "region": "all"}]
    ref = {"A": act(A), "B_EQ": act(B_EQ), "B_NE": act(B_NE), "B_FW": act(B_FW)}
    ph.CALL_STATE.update(step=40, grasped=False)
    checks = {
        "self": (A, {"source_map": {A: A}, "kv": allkv}, "A"),
        "eq_kv_all": (A, {"source_map": {A: B_EQ}, "kv": allkv}, "B_EQ"),
        "eq_resid0_word": (A, {"source_map": {A: B_EQ}, "resid": [{"layer": 0, "region": "word"}]}, "B_EQ"),
        "eq_resid0_instr": (A, {"source_map": {A: B_EQ}, "resid": [{"layer": 0, "region": "instr"}]}, "B_EQ"),
        "fw_resid0_instr": (A, {"source_map": {A: B_FW}, "resid": [{"layer": 0, "region": "instr"}]}, "B_FW"),
        "ne_kv_all": (A, {"source_map": {A: B_NE}, "kv": allkv}, "B_NE"),
        "ne_txt_img": (A, {"source_map": {A: B_NE}, "kv": [{"layers": L, "region": "text"},
                                                          {"layers": L, "region": "img"}]}, "B_NE"),
        "steps_all": (A, {"source_map": {A: B_EQ}, "kv": allkv, "kv_steps": list(range(10))}, "B_EQ"),
        "steps_none": (A, {"source_map": {A: B_EQ}, "kv": allkv, "kv_steps": []}, "A"),
        "res_s3_back3": (A, {"source_map": {A: B_EQ}, "resid": [{"layer": 3, "region": "instr"},
                                                                {"layer": 3, "region": "instr", "from": "target"}]},
                         "A"),
        "res_s0_back9_all": (A, {"source_map": {A: B_EQ}, "resid": [
            {"layer": 0, "region": "instr"}, {"layer": 9, "region": "all", "from": "target"}],
            "pin": [{"region": "all", "layers": L}]}, "A"),
        "pin_all": (A, {"source_map": {A: B_EQ}, "resid": [{"layer": 0, "region": "word"}],
                        "pin": [{"region": "all", "layers": L}]}, "A"),
        "when_skip": (A, {"source_map": {A: B_EQ}, "kv": allkv, "when": {"grasped": True}}, "A"),
        "when_hit": (A, {"source_map": {A: B_EQ}, "kv": allkv, "when": {"grasped": False, "steps": [0, 300]}},
                     "B_EQ"),
        "eq_attn_mlp_all": (A, {"source_map": {A: B_EQ}, "resid": [{"layer": 0, "region": "word"}],
                                "attn": [{"layer": i, "region": "all"} for i in L],
                                "mlp": [{"layer": i, "region": "all"} for i in L]}, "B_EQ"),
        "attn_mlp_pin": (A, {"source_map": {A: B_EQ}, "resid": [{"layer": 0, "region": "word"}],
                             "attn": [{"layer": i, "region": "all"} for i in L],
                             "mlp": [{"layer": i, "region": "all"} for i in L],
                             "pin": [{"region": "all", "layers": L}]}, "A"),
        "self_attn_img": (A, {"source_map": {A: A}, "attn": [{"layer": i, "region": "img"} for i in L],
                              "mlp": [{"layer": i, "region": "img"} for i in L]}, "A"),
    }
    rows = []
    for name, (sent, spec, want) in checks.items():
        x = act(sent, spec)
        diff = float((x - ref[want]).abs().max())
        other = "A" if want != "A" else "B_EQ"
        rows.append(dict(check=name, want=want, max_abs=diff, vs_other=float((x - ref[other]).abs().max())))
        print(f"{name:16s} == {want:5s} max|Δ| {diff:.3g}  (vs {other} {rows[-1]['vs_other']:.3g})", flush=True)
    # partial patches move the action somewhere in between (not a check, a sanity print)
    for name, spec in {"eq_kv_cam2_L12-14": {"source_map": {A: B_EQ}, "kv": [{"layers": [12, 13, 14],
                                                                                "region": "cam2"}]},
                       "eq_kv_steps0-4": {"source_map": {A: B_EQ}, "kv": allkv, "kv_steps": [0, 1, 2, 3, 4]},
                       "ne_attn_img_all": {"source_map": {A: B_NE}, "attn": [{"layer": i, "region": "img"} for i in L],
                                           "pin": [{"region": "text", "layers": L}]},
                       "ne_mlp_img_all": {"source_map": {A: B_NE}, "mlp": [{"layer": i, "region": "img"} for i in L],
                                          "pin": [{"region": "text", "layers": L}]}}.items():
        x = act(A, spec)
        ax = (ref["B_NE"] if name.startswith("ne_") else ref["B_EQ"]) - ref["A"]
        proj = float(((x - ref["A"]) * ax).sum() / (ax * ax).sum())
        print(f"{name:20s} proj on B−A {proj:.3f}", flush=True)
        rows.append(dict(check=name, want="between", max_abs=None, vs_other=None, proj=proj))
    ok = all(r["max_abs"] == 0.0 for r in rows if r["max_abs"] is not None)
    print("ALL CHECKS BIT-IDENTICAL" if ok else "SOME CHECKS DIFFER", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
