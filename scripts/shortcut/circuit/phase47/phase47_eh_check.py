"""T109 closed-loop expert_heads checks: bit-exact identities + agreement with the phase47 open-loop rows.

Usage (sc-layout venv, PYTHONPATH=<repo>/src, one GPU): python phase47_eh_check.py <patch_hooks.py> ga0b1,oa0b2 2 <out.json>
(the patch_hooks file is loaded explicitly so a candidate version can be checked before it replaces the shared one;
result of 12-31: /outputs/VLA-MI/circuit_tracing/phase47_heads/closed/eh_check.json)"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
SC = Path("/workspace/VLA-MI/scripts/shortcut")
for p in (SC, SC / "circuit", SC / "sae", SC / "circuit" / "phase43", SC / "circuit" / "phase47"):
    sys.path.insert(0, str(p))
spec_ = importlib.util.spec_from_file_location("patch_hooks", sys.argv[1])
ph = importlib.util.module_from_spec(spec_); sys.modules["patch_hooks"] = ph; spec_.loader.exec_module(ph)
import torch
from collect import noise_for
from common import load_policy
policy, pre, *_ = load_policy("pi05", "openpi:pi05_libero", "libero_goal", 5, "cuda")
model = policy.model
nshape = (model.config.chunk_size, model.config.max_action_dim)
OUT = Path("/outputs/VLA-MI/circuit_tracing/phase47_heads/libero_topk")
names = json.loads((OUT / "rows.json").read_text())
ALL = list(range(18))
res = {}
for pid in sys.argv[2].split(","):
    z = np.load(OUT / "pairs" / f"{pid}.npz")
    meta, frames = json.loads(str(z["meta"])), json.loads(str(z["frames"]))
    a_txt, b_txt = meta["instr_a"], meta["instr_b"]
    for fi in range(int(sys.argv[3])):
        fr = frames[fi]
        with np.load(fr["wire"]) as w:
            d = {k: w[k] for k in ("image", "image2", "state")}
        c = fr["call"]
        img = torch.from_numpy(d["image"][c]).permute(2, 0, 1).float().div(255)
        img2 = torch.from_numpy(d["image2"][c]).permute(2, 0, 1).float().div(255)
        st = torch.from_numpy(d["state"][c]).float()
        batch = pre({"observation.images.image": img[None], "observation.images.image2": img2[None],
                     "observation.state": st[None], "task": [a_txt]})
        noise = noise_for(np.array([fr["ep_key"]]), np.array([c]), nshape, 0).cuda()

        def run(spec):
            if spec is not None:
                ph.attach_patch(policy, spec)
            try:
                with torch.inference_mode():
                    return policy.predict_action_chunk(batch, noise=noise)[0].float(), dict(ph._ACTIVE.get(id(policy), {}).get("stats", {}))
            finally:
                if spec is not None:
                    ph.detach_patch(policy)

        base = {"source_map": {a_txt: b_txt}}
        S = {
            "base_A": None,
            "kv_img": {**base, "kv": [{"layers": ALL, "region": "img"}]},
            "sE_L14": {**base, "kv": [{"layers": [14], "region": "img"}]},
            "sE_top2": {**base, "kv": [{"layers": [14], "region": "img"}],
                        "expert_heads": [{"layer": 14, "heads": [1, 0], "read": "patched"}]},
            "nE_L14": {**base, "kv": [{"layers": [L for L in ALL if L != 14], "region": "img"}]},
            "nE_top2": {**base, "kv": [{"layers": ALL, "region": "img"}],
                        "expert_heads": [{"layer": 14, "heads": [1, 0], "read": "clean"}]},
            # identities
            "id_all8_patched": {**base, "kv": [{"layers": [14], "region": "img"}],
                                "expert_heads": [{"layer": 14, "heads": list(range(8)), "read": "patched"}]},
            "id_none_patched": {**base, "kv": [{"layers": [14], "region": "img"}],
                                "expert_heads": [{"layer": 14, "heads": [], "read": "patched"}]},
            "id_all8_clean": {**base, "kv": [{"layers": ALL, "region": "img"}],
                              "expert_heads": [{"layer": 14, "heads": list(range(8)), "read": "clean"}]},
        }
        A = {}
        stats = {}
        for k, sp in S.items():
            A[k], stt = run(sp)
            stats[k] = {kk: dict(v) for kk, v in stt.items() if kk in ("expert_heads",)}
        r = {"id_all8_patched_vs_sE_L14": float((A["id_all8_patched"] - A["sE_L14"]).abs().max()),
             "id_none_patched_vs_base_A": float((A["id_none_patched"] - A["base_A"]).abs().max()),
             "id_all8_clean_vs_nE_L14": float((A["id_all8_clean"] - A["nE_L14"]).abs().max()),
             "eh_stats_sE_top2": stats["sE_top2"], "eh_stats_nE_top2": stats["nE_top2"]}
        # open-loop agreement on the executed chunk (10 x 7), relative to ||a_B - a_A|| of the open-loop frame
        acts = z["act"][fi].astype(np.float32)  # (rows, 10, 7)
        bA, bB = z["base"][fi][0], z["base"][fi][1]
        dn = float(np.linalg.norm(bB - bA))
        omap = {"base_A": "E:none", "kv_img": "E:all", "sE_L14": "sE:lay1", "sE_top2": "sE:top2",
                "nE_L14": "nE:lay1", "nE_top2": "nE:top2"}
        for k, row in omap.items():
            o = acts[names.index(row)]
            cl = A[k][:10, :7].cpu().numpy()
            r[f"open_{k}_rel"] = float(np.linalg.norm(cl - o) / dn)
        r["dist"] = dn
        res[f"{pid}/{fi}"] = r
        print(pid, fi, json.dumps(r), flush=True)
Path(sys.argv[4]).write_text(json.dumps(res, indent=1))
