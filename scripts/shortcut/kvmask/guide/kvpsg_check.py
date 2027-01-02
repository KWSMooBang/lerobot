"""KV-PSG offline check (VLA-paper request, no rollouts): can PSG's grounding term be reproduced as KV-cache guidance?

PSG's grounding contrast uses the prefix with main-camera rows blocked from the noun-phrase columns (cam1 -/-> name,
KV_g). KV-PSG edits the cache X^ = X+ + g (X+ - X_g) (vguide machinery: region, layers, V only / V with the per-token
norm restore / K and V) and runs ONE expert pass on it.
Frames: t0 = the wire t = 0 frames of the PoC v2 OOD manifest episodes (poc2_vis first_pro / first_cf, 609);
pre = the first-close query of the l1617 frame dumps (PP-O t0/6/7/8/9, PP-S t1/4, PT-S t8, CF-S t9/12; <= 20 episodes
per task). Subset labels by (block, task) from poc2/manifest.json. Same noise per frame for every condition.
References: base (full read), psg (configs "psg": v_d + 5 (v - v_g), 3 expert passes), kow_vg (kow_vg_g075), ko_wall,
vlin_g = v + g (v - v_g) (velocity-space extrapolation on the full read, g = 1, 2, 5).
(a) keep_only cam1 + cam2 (PSG's base read), vguide on cam1 or img, V / Vn / KV, layers 0-17 or 8-17, g = 1, 2, 5.
(b) full read (keep_only all), every prefix token edited, K and V, all layers, g = 1, 2, 5 (compare with vlin_g).
Extra: wrist F = |V+ - V-|_F / |V+|_F over cam2, L8-17 mean, V- = img -/-> instr (kow_vg's contrast), per frame.
Writes actions.npz (cond -> (N, 50, 7)), frames.csv (meta + wrist F + per-condition expert output norm / base);
score with kvpsg_tab.py.
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python kvpsg_check.py --out <dir>
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spec_check as SC  # noqa: E402  (loads smoke_pi, patches the eager attention for the output-norm capture)

gh, load_any, OBS_STATE = SC.gh, SC.load_any, SC.OBS_STATE
A18 = list(range(18))
G = list(range(8, 18))
PFX = [{"rows": "cam1", "cols": "name"}]
VIS = "/outputs/VLA-activation-masking-train/kvmask/guide/shortcut_analysis/poc2_vis"
L1617 = "/outputs/VLA-activation-masking-train/kvmask/guide/shortcut_analysis/l1617/frames"


def load_frames(per_task: int) -> list[dict]:
    man = json.load(open(HERE / "poc2" / "manifest.json"))
    sub = {(m["block"], m["task"]): m["subset"] for m in man}
    out = []
    for f in ("first_pro.npz", "first_cf.npz"):
        zf = np.load(f"{VIS}/{f}")
        z = {k: zf[k] for k in ("block", "task", "init", "image", "image2", "state", "instruction")}
        for j in range(len(z["block"])):
            bl, t, i = str(z["block"][j]), int(z["task"][j]), int(z["init"][j])
            out.append({"block": bl, "task": t, "init": i, "phase": "t0", "subset": sub.get((bl, t), "?"),
                        "image": z["image"][j], "image2": z["image2"][j], "state": z["state"][j],
                        "instruction": str(z["instruction"][j]),
                        "seed": zlib.crc32(f"{bl}/{t}/{i}/t0".encode())})
    for d, bmap in SC.BLOCK.items():  # the first-close query of each dumped episode (arrays read once per file)
        cnt: dict = {}
        for f in sorted(Path(L1617, d).glob("*.npz")):
            z = np.load(f)
            seed = int(z["seed"])
            t, i = (seed // 100) % 100, seed % 100
            fcq = int(z["first_close_q"])
            if t not in bmap or fcq < 0 or cnt.get(t, 0) >= per_task:
                continue
            q = [int(x) for x in z["query"]]
            if fcq not in q:
                continue
            j = q.index(fcq)
            cnt[t] = cnt.get(t, 0) + 1
            bl = bmap[t]
            out.append({"block": bl, "task": t, "init": i, "phase": "pre", "subset": sub.get((bl, t), "?"),
                        "image": np.array(z["image"][j]), "image2": np.array(z["image2"][j]),
                        "state": np.array(z["state"][j]), "instruction": str(z["instruction"]),
                        "seed": zlib.crc32(f"{bl}/{t}/{i}/q{fcq}".encode())})
    return out


def conditions(C: dict) -> dict:
    c = {"base": {}, "psg": C["psg"], "kow_vg": C["kow_vg_g075"], "ko_wall": C["ko_wall"]}
    for g in (1, 2, 5):
        c[f"vlin_g{g}"] = {"terms": [{"prefix": PFX, "w": float(g)}]}
    ko = [{"region": "cam1", "layers": A18}, {"region": "cam2", "layers": A18}]
    for reg in ("cam1", "img"):
        for tgt in ("V", "Vn", "KV"):
            for ln, lay in (("L0_17", A18), ("L8_17", G)):
                for g in (1, 2, 5):
                    vg = {"prefix": PFX, "gamma": float(g), "region": reg, "layers": lay, "norm": tgt == "Vn"}
                    if tgt == "KV":
                        vg["alpha_k"] = 1.0
                    c[f"a_{reg}_{tgt}_{ln}_g{g}"] = {"keep_only": ko, "vguide": vg}
    for g in (1, 2, 5):
        c[f"b_full_KV_g{g}"] = {"keep_only": [{"region": "all", "layers": A18}],
                                "vguide": {"prefix": PFX, "gamma": float(g), "region": "all", "layers": A18,
                                           "norm": False, "alpha_k": 1.0}}
    return c


VISF: dict = {}


def vis_probe(cache, st, run_prefix, stats):
    """Records the wrist value flux per sample (no edit)."""
    m = run_prefix([{"rows": "img", "cols": "instr"}])
    col = st["reg"]["cam2"][:, None, :, None].float()
    fs = []
    for L in G:
        vp, vm = cache.layers[L].values.float(), m.layers[L].values.float()
        fs.append(((vp - vm) * col).flatten(1).norm(dim=1) / ((vp * col).flatten(1).norm(dim=1) + 1e-6))
    VISF["F"] = torch.stack(fs).mean(0).cpu()
    return cache


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--per_task", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fr = load_frames(a.per_task)
    if a.limit:
        fr = fr[:: max(1, len(fr) // a.limit)][: a.limit]
    print(len(fr), "frames", flush=True)
    Lp = load_any("openpi:pi05_libero", None, "libero_object", 5, "cuda")
    pol, pre = Lp.policy, Lp.pre
    SC.CAP["ecfg"] = pol.model.paligemma_with_expert.gemma_expert.model.layers[0].self_attn.config
    conds = conditions(json.load(open(HERE / "configs.json")))
    conds["visprobe"] = {"keep_only": [{"region": "cam2", "layers": A18}], "cache_edit": vis_probe}
    print(len(conds), "conditions", flush=True)
    acts = {k: [] for k in conds}
    onorm = {k: [] for k in conds}
    rows = []
    for i in range(0, len(fr), a.bs):
        rs = fr[i:i + a.bs]
        t = lambda k: torch.from_numpy(np.stack([r[k] for r in rs])).permute(0, 3, 1, 2).float() / 255  # noqa: E731
        b = pre({"observation.images.image": t("image"), "observation.images.image2": t("image2"),
                 OBS_STATE: torch.from_numpy(np.stack([r["state"] for r in rs])).float(),
                 "task": [r["instruction"] for r in rs]})
        nz = torch.stack([torch.randn((pol.config.chunk_size, pol.config.max_action_dim),
                                      generator=torch.Generator().manual_seed(r["seed"])) for r in rs]).cuda()
        for nm, spec in conds.items():
            gh.attach_guide(pol, spec)
            SC.CAP.update({"on": True, "acc": {}, "calls": {}})
            with torch.inference_mode():
                pol.reset()
                o = pol.predict_action_chunk(b, noise=nz).float().cpu()
            SC.CAP["on"] = False
            pol._guide_detach()
            acts[nm].append(o[..., :7].numpy())
            on = sum(SC.CAP["acc"][("onorm", L)] / SC.CAP["calls"][L] for L in G) / len(G)
            onorm[nm].append(on.numpy())
        for j, r in enumerate(rs):
            rows.append({"i": i + j, "block": r["block"], "task": r["task"], "init": r["init"], "phase": r["phase"],
                         "subset": r["subset"], "wristF": float(VISF["F"][j])})
        print(f"{i + len(rs)}/{len(fr)}", flush=True)
    A = {k: np.concatenate(v) for k, v in acts.items()}
    ON = {k: np.concatenate(v) for k, v in onorm.items()}
    np.savez_compressed(out / "actions.npz", **A)
    for j, r in enumerate(rows):
        for k in conds:
            r[f"on_{k}"] = float(ON[k][j] / ON["base"][j])
    with open(out / "frames.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
