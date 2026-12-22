"""Circuit tracing T095 (stage 33): how the action expert uses the VLM KV cache across denoising steps (open-loop).

On the recorded calls of A's own rollouts (phase26_screen.frames_for), for each pair A→B of the root (one noise per
frame shared by every row):

  1. commit curve: the clean-action estimate x̂0(k) = x_k − t_k · v_k after each denoising step k, under A's cache and
     under B's cache (and B's image keys/values only); commit_k = ⟨x̂0_X(k) − x̂0_A(k), a_B − a_A⟩ / ‖a_B − a_A‖²
     = how much of the final A→B difference the estimate already holds at step k.
  2. attention: under A's cache, per step k × expert layer L × prefix region (cam1, cam2, text, bos), the attention
     mass of the action tokens (mean over heads and tokens) and the first-order value contribution
     dvc = mean_q,h ‖Σ_{j∈region} w_qj (v_B,j − v_A,j)‖ (what the region's B values would add at that read).
  3. patch grid: B's keys/values of a region (img · cam2 · cam1 · text) × layer band × denoising-step set (the other
     steps / layers / positions read A's) → proj = ⟨a_X − a_A, a_B − a_A⟩ / ‖a_B − a_A‖²; plus key-only / value-only
     (img) × step set.

Usage: python phase34_steps.py run --root <phase30-like root> --gpu 6 --checkpoint openpi:pi05_libero
                                   [--pair-ids ...] [--suites ...] [--limit-a 1 --limit-frames 2] --out-name steps
"""

from __future__ import annotations

import argparse
import json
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
from phase26_screen import CAM, N_LAYERS, frames_for  # noqa: E402

BANDS = {"all": None, "L0-11": list(range(0, 12)), "L8-15": list(range(8, 16)), "L12-13": [12, 13], "L14": [14],
         "L15-17": [15, 16, 17]}
STEP_SETS = {"all": None, "s0-4": range(0, 5), "s5-9": range(5, 10), "s0-6": range(0, 7), "s7-9": range(7, 10),
             "s8-9": range(8, 10), "s9": range(9, 10)}
REGIONS = ("img", "cam2", "cam1", "text")


def run(args: argparse.Namespace) -> None:
    root = Path(args.root)
    out = root / args.out_name
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    import transformers.models.gemma.modeling_gemma as mg
    from transformers.cache_utils import DynamicCache

    from collect import gpu_lock, noise_for
    from common import load_policy
    from phase11_listen import listen_tools

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    pairs = pd.read_csv(root / "pairs.csv")
    pairs = pairs[(pairs.set != "self") & pairs.suite.isin(args.suites.split(","))]
    if args.pair_ids:
        pairs = pairs[pairs.id.isin(args.pair_ids.split(","))]
    groups = list(pairs.groupby(["suite", "a"]))
    if args.limit_a:
        groups = groups[: args.limit_a]

    # eager attention for the action expert that records region mass and the value-difference contribution
    orig_eager = mg.eager_attention_forward
    st: dict[str, Any] = {"on": False, "i": 0}

    def eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):  # noqa: ANN001, ANN202
        if not st["on"]:
            return orig_eager(module, query, key, value, attention_mask, scaling, dropout, **kw)
        ks = mg.repeat_kv(key, module.num_key_value_groups)
        vs = mg.repeat_kv(value, module.num_key_value_groups)
        w = torch.matmul(query, ks.transpose(2, 3)) * scaling
        if attention_mask is not None:
            w = w + attention_mask
        w = torch.nn.functional.softmax(w, dim=-1, dtype=torch.float32)
        L, k = st["i"] % N_LAYERS, st["i"] // N_LAYERS
        lp = st["lp"]
        wp = w[..., :lp]  # (n, H, q, lp)
        dv = st["dv"][L]  # (n, 1, lp, d) float
        for nm, pos in st["regions"].items():
            m = pos.float()
            st["mass"][k, L, nm] = (wp * m).sum(-1).mean((1, 2)).cpu()  # (n,)
            st["dvc"][k, L, nm] = torch.matmul(wp * m, dv).norm(dim=-1).mean((1, 2)).cpu()
        st["i"] += 1
        return torch.matmul(w.to(query.dtype), vs).transpose(1, 2).contiguous(), w

    mg.eager_attention_forward = eager

    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)
        policy, pre, *_ = load_policy("pi05", args.checkpoint, "libero_goal", 5, "cuda")
        model = policy.model
        prefix, sample, _ = listen_tools(policy)
        nshape = (model.config.chunk_size, model.config.max_action_dim)
        N = model.config.num_inference_steps

        def batch_for(d: Any, c: int, sents: list[str]) -> dict:
            n = len(sents)
            img = torch.from_numpy(d["image"][c]).permute(2, 0, 1).float().div(255)
            img2 = torch.from_numpy(d["image2"][c]).permute(2, 0, 1).float().div(255)
            stt = torch.from_numpy(d["state"][c]).float()
            return pre({"observation.images.image": img[None].repeat(n, 1, 1, 1),
                        "observation.images.image2": img2[None].repeat(n, 1, 1, 1),
                        "observation.state": stt[None].repeat(n, 1), "task": list(sents)})

        def traj(padP: Any, LP: list, padQ: Any, LQ: list, noise: Any, steps: Any = None,
                 chunk: int = 48) -> tuple[Any, Any]:
            """Euler sampler; rows read cache P at the steps in `steps` (None = all), Q at the others.
            Returns (final actions (n, H, 7), clean estimates per step (n, N, H, 7))."""
            fin, est = [], []
            for i in range(0, padP.shape[0], chunk):
                sl = slice(i, i + chunk)
                cP = DynamicCache(tuple((kk[sl], vv[sl], sw) for kk, vv, sw in LP))
                cQ = DynamicCache(tuple((kk[sl], vv[sl], sw) for kk, vv, sw in LQ))
                n = padP[sl].shape[0]
                x = noise.expand(n, -1, -1).clone()
                xs = []
                for k in range(N):
                    t = 1.0 - k / N
                    use = steps is None or k in steps
                    tt = torch.full((n,), t, device=x.device, dtype=torch.float32)
                    v = model.denoise_step(prefix_pad_masks=(padP if use else padQ)[sl],
                                           past_key_values=cP if use else cQ, x_t=x, timestep=tt)
                    xs.append((x - t * v)[:, :, :7].float())
                    x = x - v / N
                fin.append(x[:, :, :7].float())
                est.append(torch.stack(xs, 1))
            return torch.cat(fin), torch.cat(est)

        def hyb(pad: Any, layers: list, specs: list) -> tuple[Any, list]:
            """rows: row i's cache with row j's keys and/or values at positions pos of layers lays.
            spec = (i, j, lays | None, pos, part 'kv'|'k'|'v', text_pad)."""
            n = pad.shape[1]
            I = torch.tensor([s[0] for s in specs], device=pad.device)
            J = torch.tensor([s[1] for s in specs], device=pad.device)
            out_l = []
            for L, (k, v, sw) in enumerate(layers):
                mk = torch.zeros(len(specs), 1, n, 1, dtype=torch.bool, device=pad.device)
                mv = torch.zeros_like(mk)
                for r, (_, _, lays, pos, part, _) in enumerate(specs):
                    if lays is None or L in lays:
                        if part in ("kv", "k"):
                            mk[r, 0, :, 0] = pos
                        if part in ("kv", "v"):
                            mv[r, 0, :, 0] = pos
                out_l.append((torch.where(mk, k[J], k[I]), torch.where(mv, v[J], v[I]), sw))
            padn = torch.stack([pad[j] if tp else pad[i] for i, j, _, _, _, tp in specs])
            return padn, out_l

        for (suite, a), grp in groups:
            fo = out / f"{suite}_a{a}.csv"
            if fo.exists():
                log(f"{fo.name} exists, skip")
                continue
            frames = frames_for(root, suite, a, args.inits, args.calls_pre, args.calls_post)
            if args.limit_frames:
                frames = frames[: args.limit_frames]
            prs = grp.to_dict("records")
            sents = [prs[0]["instr_a"]] + [p["instr_b"] for p in prs]
            nb = len(prs)
            log(f"{suite} A={a}: {nb} pairs, {len(frames)} frames")
            rows, arows, crow = [], [], []
            checks: dict[str, float] = {}
            t0 = time.time()
            for fi, fr in enumerate(frames):
                d = np.load(fr["wire"])
                noise = noise_for(np.array([fr["ep_key"]]), np.array([fr["call"]]), nshape, 0).cuda()
                meta = dict(suite=suite, a=a, init=fr["init"], call=fr["call"], t=fr["t"], phase=fr["phase"])
                with torch.inference_mode():
                    pad, layers, tokens, masks = prefix(batch_for(d, fr["call"], sents))
                    lp, lt = pad.shape[1], tokens.shape[1]
                    off = lp - lt
                    txt = torch.zeros(lp, dtype=torch.bool, device=pad.device)
                    txt[off:] = True
                    regs = {nm: torch.zeros(lp, dtype=torch.bool, device=pad.device) for nm in CAM}
                    for nm, (p0, p1) in CAM.items():
                        regs[nm][p0:min(p1, off)] = True
                    # own runs: row 0 = A, rows 1.. = B's
                    fin, est = traj(pad, layers, pad, layers, noise)
                    aA, aB = fin[0], fin[1:]
                    dAB = (aB - aA).flatten(1)
                    den = (dAB * dAB).sum(1)

                    def proj(x: Any) -> Any:
                        return (((x - aA).flatten(1) * dAB).sum(1) / den).cpu().numpy()

                    rel = (dAB.norm(dim=1) / aA.flatten().norm()).cpu().numpy()
                    ref = sample(pad[:1], [(k[:1], v[:1], sw) for k, v, sw in layers], noise)[0, :, :7].float()
                    checks.setdefault("manual_vs_sampler", 0.0)
                    checks["manual_vs_sampler"] = max(checks["manual_vs_sampler"],
                                                      float((ref - aA).abs().max() / aA.abs().max()))
                    # 1. commit curves: B's whole cache vs A's at each step; B's image KV only
                    eA = est[0]
                    hb = hyb(pad, layers, [(0, jb, None, regs["img"], "kv", False) for jb in range(1, nb + 1)])
                    _, est_img = traj(hb[0], hb[1], hb[0], hb[1], noise)
                    for k in range(N):
                        for tag, e in (("all", est[1:]), ("img", est_img)):
                            c = (((e[:, k] - eA[k]).flatten(1) * dAB).sum(1) / den).cpu().numpy()
                            for r, p in enumerate(prs):
                                crow.append(dict(pair=p["id"], **meta, step=k, cond=tag, commit=float(c[r])))
                    # 2. attention under A's cache (rows = A's cache repeated per pair), dv = B − A values
                    st["lp"] = lp
                    st["regions"] = {"cam1": regs["cam1"], "cam2": regs["cam2"], "text": txt & pad[0],
                                     "bos": torch.zeros_like(txt)}
                    st["regions"]["bos"][off] = True
                    st["regions"]["text"][off] = False
                    st["dv"] = {L: (v[1:] - v[:1]).float() for L, (_, v, _) in enumerate(layers)}  # (nb,1,lp,d)
                    st["mass"], st["dvc"] = {}, {}
                    rep = hyb(pad, layers, [(0, 0, None, regs["img"], "kv", False)] * nb)
                    st["on"], st["i"] = True, 0
                    traj(rep[0], rep[1], rep[0], rep[1], noise, chunk=nb)
                    st["on"] = False
                    for (k, L, nm), mval in st["mass"].items():
                        dvv = st["dvc"][k, L, nm].numpy()
                        for r, p in enumerate(prs):
                            arows.append(dict(pair=p["id"], **meta, step=k, layer=L, region=nm,
                                              mass=float(mval[r]), dvc=float(dvv[r])))
                    # 3. patch grid
                    base = hyb(pad, layers, [(0, 0, None, regs["img"], "kv", False)] * nb)
                    conds = []
                    for rg in REGIONS:
                        for bn, lays in BANDS.items():
                            if rg == "text" and bn != "all":
                                continue
                            conds.append((f"kv_{rg}_{bn}", rg, lays, "kv"))
                    conds += [(f"{part}_img_all", "img", None, part) for part in ("k", "v")]
                    for cname, rg, lays, part in conds:
                        pos = (txt & (pad[0] | pad[1:].any(0))) if rg == "text" else regs[rg]
                        hp = hyb(pad, layers, [(0, jb, lays, pos, part, rg == "text") for jb in range(1, nb + 1)])
                        for sn, stp in STEP_SETS.items():
                            x, _ = traj(hp[0], hp[1], base[0], base[1], noise, None if stp is None else set(stp))
                            pj = proj(x)
                            for r, p in enumerate(prs):
                                rows.append(dict(pair=p["id"], **meta, rel=float(rel[r]), cond=f"{cname}@{sn}",
                                                 proj=float(pj[r])))
                    if fi == 0:
                        hp = hyb(pad, layers, [(0, jb, None, torch.ones_like(txt), "kv", True)
                                               for jb in range(1, nb + 1)])
                        x, _ = traj(hp[0], hp[1], base[0], base[1], noise)
                        checks["all_from_B_vs_B"] = float((x - aB).abs().max() / aB.abs().max())
                        checks["none_vs_A"] = float(np.abs(proj(traj(base[0], base[1], base[0], base[1],
                                                                     noise)[0])).max())
                        log(f"  checks {checks}")
                log(f"  frame {fi}: {time.time() - t0:.0f}s")
            pd.DataFrame(crow).to_csv(out / f"{suite}_a{a}_commit.csv", index=False)
            pd.DataFrame(arows).to_csv(out / f"{suite}_a{a}_attn.csv.gz", index=False)
            (out / f"{suite}_a{a}_checks.json").write_text(json.dumps(checks))
            pd.DataFrame(rows).to_csv(fo, index=False)
            log(f"  wrote {fo.name}: {len(rows)} rows, {time.time() - t0:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--gpu", type=int, default=6)
    ap.add_argument("--checkpoint", default="openpi:pi05_libero")
    ap.add_argument("--suites", default="libero_goal,libero_object")
    ap.add_argument("--inits", type=int, default=5)
    ap.add_argument("--calls-pre", type=int, default=2)
    ap.add_argument("--calls-post", type=int, default=2)
    ap.add_argument("--pair-ids", default="")
    ap.add_argument("--out-name", default="steps")
    ap.add_argument("--limit-a", type=int, default=0)
    ap.add_argument("--limit-frames", type=int, default=0)
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
