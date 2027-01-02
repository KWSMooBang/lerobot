"""PoC v2: can a model-internal signal tell whether the instructed target is in the wrist view at t = 0?
First frames (poc2/first_obs.py npz) → one prefix pass each (eager attention on the VLM layers, all 18 layers
recorded from the single prefix call), per frame and layer (head mean):
  tgt2w / tgt2a: mass from target rows (first noun phrase) to wrist / agentview columns, mean over target tokens;
  nam2w / nam2a: same from every noun-phrase token ("name", PSG's rule);
  w2tgt / a2tgt: mass from wrist / agentview rows to target columns, mean over the camera's patches;
  w2tgt_max: max over wrist patches of their mass to the target columns.
Label: VLA-paper's (target ≥ 50 px in the t = 0 wrist segmentation; kowvg_gap/vis_t0 + its target table).
  python poc2_vis_proxy.py --frames a.npz,b.npz --labels labels.csv --out dir"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.argv, _argv = [sys.argv[0]], sys.argv
import smoke_pi  # noqa: E402,F401
from smoke_pi import guide_hooks as gh, load_any  # noqa: E402

sys.argv = _argv
from lerobot.utils.constants import OBS_STATE  # noqa: E402

FEATS = ("tgt2w", "tgt2a", "nam2w", "nam2a", "w2tgt", "a2tgt", "w2tgt_max")


def auc(x: np.ndarray, y: np.ndarray) -> float:
    pos, neg = x[y == 1], x[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Z = [np.load(f) for f in a.frames.split(",")]
    F = {k: np.concatenate([z[k] for z in Z]) for k in ("block", "task", "init", "image", "image2", "state",
                                                          "instruction")}
    lab = {(r["block"], int(r["task"]), int(r["init"])): int(r["visible"]) for r in csv.DictReader(open(a.labels))}
    L = load_any("openpi:pi05_libero", None, "libero_object", 5, "cuda")
    pol, pre = L.policy, L.pre
    layers = pol.model.paligemma_with_expert.paligemma.model.language_model.layers
    lm_cfg = layers[0].self_attn.config
    rec: dict = {}

    def hook(Ly: int):
        def f(m, args, kwargs, output):
            if Ly in rec or not isinstance(output, tuple) or output[1] is None:
                return
            rec[Ly] = output[1].float().mean(1)  # (B, Q, K) head mean
        return f

    hs = [layers[i].self_attn.register_forward_hook(hook(i), with_kwargs=True) for i in range(len(layers))]
    rows = []
    N = len(F["block"])
    for i in range(0, N, a.bs):
        sl = slice(i, min(N, i + a.bs))
        t = lambda k: torch.from_numpy(F[k][sl]).permute(0, 3, 1, 2).float() / 255  # noqa: E731
        b = pre({"observation.images.image": t("image"), "observation.images.image2": t("image2"),
                 OBS_STATE: torch.from_numpy(F["state"][sl]).float(), "task": [str(s) for s in F["instruction"][sl]]})
        h = gh.attach_guide(pol, {"keep_only": [{"region": "all", "layers": list(range(18))}]})
        rec.clear()
        impl = lm_cfg._attn_implementation
        lm_cfg._attn_implementation = "eager"
        try:
            with torch.inference_mode():
                pol.reset()
                pol.predict_action_chunk(b)
        finally:
            lm_cfg._attn_implementation = impl
        reg = {k: gh._ZERO_STATE["st"]["reg"][k].float() for k in ("cam1", "cam2", "name", "target")}
        pol._guide_detach()
        del h
        for Ly in sorted(rec):
            A = rec[Ly]  # (B, P, P)
            P = A.shape[-1]
            rg = {k: v[:, :P] for k, v in reg.items()}

            def rowmass(rk: str, ck: str) -> torch.Tensor:
                m = (A * rg[ck][:, None, :]).sum(-1)  # (B, Q): each row's mass to the column region
                return (m * rg[rk]).sum(-1) / rg[rk].sum(-1).clamp(min=1)

            w2t = (A * rg["target"][:, None, :]).sum(-1)  # (B, Q)
            fe = {"tgt2w": rowmass("target", "cam2"), "tgt2a": rowmass("target", "cam1"),
                  "nam2w": rowmass("name", "cam2"), "nam2a": rowmass("name", "cam1"),
                  "w2tgt": rowmass("cam2", "target"), "a2tgt": rowmass("cam1", "target"),
                  "w2tgt_max": (w2t * rg["cam2"] - (1 - rg["cam2"])).max(-1).values}
            for j in range(sl.stop - sl.start):
                k = (str(F["block"][sl][j]), int(F["task"][sl][j]), int(F["init"][sl][j]))
                rows.append({"block": k[0], "task": k[1], "init": k[2], "layer": Ly, "visible": lab.get(k, -1),
                             **{n: float(v[j]) for n, v in fe.items()}})
        print(f"{sl.stop}/{N}", flush=True)
    for hh in hs:
        hh.remove()
    with open(out / "vis_proxy_frames.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # AUC per layer: each raw feature and the wrist / (wrist + agentview) ratios
    tab = []
    for Ly in sorted({r["layer"] for r in rows}):
        rs = [r for r in rows if r["layer"] == Ly and r["visible"] >= 0]
        y = np.array([r["visible"] for r in rs])
        cols = {n: np.array([r[n] for r in rs]) for n in FEATS}
        cols["tgt_ratio"] = cols["tgt2w"] / (cols["tgt2w"] + cols["tgt2a"] + 1e-9)
        cols["nam_ratio"] = cols["nam2w"] / (cols["nam2w"] + cols["nam2a"] + 1e-9)
        cols["w_vs_a_tgt"] = cols["w2tgt"] / (cols["w2tgt"] + cols["a2tgt"] + 1e-9)
        for n, x in cols.items():
            tab.append({"layer": Ly, "feature": n, "auc": auc(x, y), "n": len(y), "n_vis": int(y.sum())})
    with open(out / "vis_proxy_auc.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tab[0]))
        w.writeheader()
        w.writerows(tab)
    best = sorted(tab, key=lambda r: -abs(r["auc"] - 0.5))[:15]
    for r in best:
        print(r)


if __name__ == "__main__":
    main()
