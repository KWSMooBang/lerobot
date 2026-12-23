"""Circuit tracing T101 (stage 39b): which camera's layout causes the LIBERO-Object visual shortcut?
Open-loop injection into the clean B task (official pi05_libero). Design from the person (2026-12-23):

  pair (a, b), e.g. oa0b1: layout a (alphabet soup) + instruction b (cream cheese) → the policy picks a's object.
  D = layout b (both cameras) + instruction b                    — B's own task: the target run (patched)
  A = layout a (both cameras) + instruction a                    — source (its image tokens also carry instruction a)
  B = layout a agentview + layout b wrist + instruction b        — source: only the agentview layout differs from D
  C = layout b agentview + layout a wrist + instruction b        — source: only the wrist layout differs from D
  T = layout a (both cameras) + instruction b                    — the shortcut condition itself (reference)
All at the same robot pose: D's own pre-grasp calls (self baseline os<b>, replayed exactly, phase39_render.py), with
layout a rendered at that pose (frames a<b>_i*.npz: imageA = layout b, image_c<a> = layout a).

Conditions: inj_<src>_<r>_<s>-<e>: the residual of camera region r (cam1 = agentview, cam2 = wrist) entering VLM
layer s is the source's, and from layer e+1 on D's again (e = 17: kept). src ∈ A, B (cam1) and A, C (cam2).
  …_pin: the same, with the action expert reading D's keys/values at the other camera (isolates the token route).
  full_<src>: the source's whole input images (= every row of that source), for reference.
Scores: projT = ⟨a_X − a_D, a_T − a_D⟩ / ‖a_T − a_D‖² (share of the shortcut reproduced), projA (toward A's own
action), and the same for the full sources. Pairs: phase30 Object shortcut (11) and follow (10, control).

Usage: python phase39_inject.py run --root <phase30> --frames <phase39/frames> --out <dir> --gpu 1
       python phase39_inject.py summarize --out <dir>
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE.parent), str(HERE.parent / "sae")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

N_LAYERS = 18
CAM = {"cam1": (0, 256), "cam2": (256, 512)}
WINDOWS = [(0, 17), (0, 3), (0, 4), (0, 7), (4, 7), (5, 17), (8, 15), (8, 17), (12, 14)]


def pick_calls(n: int, k: int) -> list[int]:
    if k <= 0 or n <= k:
        return list(range(n))
    if k == 1:
        return [n // 2]
    return sorted({int(round(j * (n - 1) / (k - 1))) for j in range(k)})


def run(args: argparse.Namespace) -> None:
    root, fdir, out = Path(args.root), Path(args.frames), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch

    from collect import gpu_lock, noise_for
    from common import load_policy
    from phase11_listen import listen_tools

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    pairs = pd.read_csv(root / "pairs.csv")
    instr = {int(r.a): r.instr_a for _, r in pairs[pairs.suite == "libero_object"].iterrows()}
    bp = pd.read_csv(root / "baseline_pairs.csv")
    bp = bp[(bp.suite == "libero_object") & bp.pair_class.isin(["shortcut", "follow"])]
    todo = [(r.id, int(r.a), int(r.b), r.pair_class) for _, r in bp.iterrows()]
    if args.pairs:
        todo = [t for t in todo if t[0] in args.pairs.split(",")]

    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)
        policy, pre, *_ = load_policy("pi05", args.checkpoint, "libero_goal", 5, "cuda")
        model = policy.model
        lm = model.paligemma_with_expert.paligemma.model.language_model
        prefix, sample, _ = listen_tools(policy)
        nshape = (model.config.chunk_size, model.config.max_action_dim)

        def ob_for(rows: list[tuple]) -> dict:
            def t(x: np.ndarray) -> Any:
                return torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).float().div(255)

            return pre({"observation.images.image": torch.stack([t(r[0]) for r in rows]),
                        "observation.images.image2": torch.stack([t(r[1]) for r in rows]),
                        "observation.state": torch.stack([torch.from_numpy(r[2]).float() for r in rows]),
                        "task": [r[3] for r in rows]})

        rec: dict[int, Any] = {}
        hk: dict[str, Any] = {"mode": None}

        def pre_hook(L: int) -> Any:
            def hook(_m: Any, args_: tuple, kwargs: dict) -> Any:
                if hk["mode"] is None:
                    return None
                h = kwargs["hidden_states"] if "hidden_states" in kwargs else args_[0]
                if hk["mode"] == "record":
                    rec[L] = h.detach().clone()
                    return None
                h = h.clone()
                for r, (s, e, pos, src) in enumerate(hk["rows"]):
                    if s == L:
                        h[r, pos] = hk["recs"][src][L][0, pos].to(h.dtype)
                    if e + 1 == L:
                        h[r, pos] = hk["recs"]["D"][L][0, pos].to(h.dtype)
                if "hidden_states" in kwargs:
                    return args_, {**kwargs, "hidden_states": h}
                return (h, *args_[1:]), kwargs

            return hook

        handles = [lm.layers[L].register_forward_pre_hook(pre_hook(L), with_kwargs=True) for L in range(N_LAYERS)]

        def samp(pad: Any, layers: list, noise: Any) -> Any:
            return sample(pad, layers, noise.expand(pad.shape[0], -1, -1))

        checks: list[dict] = []
        for pid, a, b, cls in todo:
            fo = out / f"{pid}.csv.gz"
            if fo.exists():
                continue
            rows_out: list[dict] = []
            t0 = time.time()
            for i in range(args.inits):
                f = fdir / f"a{b}_i{i}.npz"
                if not f.exists():
                    continue
                z = np.load(f)
                for k in pick_calls(len(z["t"]), args.calls):
                    ep_key = 87000 + 1000 + 10 * b + i
                    noise = noise_for(np.array([ep_key]), np.array([int(z["call"][k])]), nshape, 0).cuda()
                    st = z["state"][k]
                    avb, wrb = z["imageA"][k], z["image2A"][k]
                    ava, wra = z[f"image_c{a}"][k], z[f"image2_c{a}"][k]
                    inputs = {"D": (avb, wrb, st, instr[b]), "A": (ava, wra, st, instr[a]),
                              "B": (ava, wrb, st, instr[b]), "C": (avb, wra, st, instr[b]),
                              "T": (ava, wra, st, instr[b])}
                    with torch.inference_mode():
                        recs, caches, acts = {}, {}, {}
                        for nm, inp in inputs.items():
                            hk["mode"] = "record"
                            caches[nm] = prefix(ob_for([inp]))
                            recs[nm] = dict(rec)
                            rec.clear()
                            hk["mode"] = None
                            acts[nm] = samp(caches[nm][0], caches[nm][1], noise)[0]
                        padD = caches["D"][0]
                        lp = padD.shape[1]
                        pos = {}
                        for nm, (p0, p1) in CAM.items():
                            pos[nm] = torch.zeros(lp, dtype=torch.bool, device=padD.device)
                            pos[nm][p0:p1] = True
                        aD, aT, aA = acts["D"], acts["T"], acts["A"]
                        dT, dA = aT - aD, aA - aD
                        nT, nA = float((dT * dT).sum()), float((dA * dA).sum())

                        def score(x: Any) -> list[tuple[float, float]]:
                            return [(float(((xi - aD) * dT).sum()) / max(nT, 1e-12),
                                     float(((xi - aD) * dA).sum()) / max(nA, 1e-12)) for xi in x]

                        res: dict[str, tuple[float, float]] = {}
                        for nm in ("A", "B", "C", "T"):
                            res[f"full_{nm}"] = score(acts[nm][None])[0]
                        specs = [(s, e, pos[r], src, f"inj_{src}_{r}_{s}-{e}")
                                 for r, srcs in (("cam1", ("A", "B")), ("cam2", ("A", "C"))) for src in srcs
                                 for s, e in WINDOWS]
                        for c0 in range(0, len(specs), args.chunk):
                            ch = specs[c0 : c0 + args.chunk]
                            hk.update(mode="patch", rows=[(s, e, p, src) for s, e, p, src, _ in ch], recs=recs)
                            pp, ll, _, _ = prefix(ob_for([inputs["D"]] * len(ch)))
                            hk["mode"] = None
                            for (_, _, _, _, nm), v in zip(ch, score(samp(pp, ll, noise)), strict=True):
                                res[nm] = v
                            # pin: the action expert reads D's keys/values at the other camera
                            ll2 = []
                            for L, (kk, vv, sw) in enumerate(ll):
                                kD, vD, _ = caches["D"][1][L]
                                m = torch.stack([pos["cam2" if "_cam1_" in nm else "cam1"]
                                                 for *_, nm in ch])[:, None, :, None]
                                ll2.append((torch.where(m, kD.expand(len(ch), -1, -1, -1), kk),
                                            torch.where(m, vD.expand(len(ch), -1, -1, -1), vv), sw))
                            for (_, _, _, _, nm), v in zip(ch, score(samp(pp, ll2, noise)), strict=True):
                                res[nm + "_pin"] = v
                        if not checks:  # B/cam1 over every layer from 0 = B's agentview input; same for C/cam2
                            checks.append({"pair": pid, "B_cam1_0-17_vs_fullB": abs(res["inj_B_cam1_0-17"][0]
                                                                                  - res["full_B"][0]),
                                           "C_cam2_0-17_vs_fullC": abs(res["inj_C_cam2_0-17"][0] - res["full_C"][0]),
                                           "fullT_projT": res["full_T"][0]})
                            log(f"check {checks[-1]}")
                    for cond, (pT, pA) in res.items():
                        rows_out.append(dict(pair=pid, cls=cls, a=a, b=b, init=i, call=int(z["call"][k]), cond=cond,
                                             projT=pT, projA=pA, distT=nT ** 0.5, distA=nA ** 0.5))
            pd.DataFrame(rows_out).to_csv(fo, index=False)
            log(f"{pid} ({cls}): {len(rows_out)} rows, {time.time() - t0:.0f}s")
        for h in handles:
            h.remove()


def summarize(args: argparse.Namespace) -> None:
    df = pd.concat([pd.read_csv(f) for f in sorted(Path(args.out).glob("oa*.csv.gz"))], ignore_index=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    for col in ("projT", "projA"):
        g = df.groupby(["cls", "pair", "cond"])[col].median().groupby(["cls", "cond"]).median().unstack(0)
        print(f"== {col}: per pair median, then median over pairs")
        print(g.round(3).to_string())
    print("distT / distA median:", df.groupby("cls")[["distT", "distA"]].median().round(3).to_dict())


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--root", required=True)
    r.add_argument("--frames", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--gpu", type=int, required=True)
    r.add_argument("--checkpoint", default="openpi:pi05_libero")
    r.add_argument("--pairs", default="")
    r.add_argument("--inits", type=int, default=5)
    r.add_argument("--calls", type=int, default=4)
    r.add_argument("--chunk", type=int, default=24)
    s = sp.add_parser("summarize")
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else summarize(a)


if __name__ == "__main__":
    main()
