"""Circuit tracing T100 (stage 39): where does the agentview information go, and what drives the LIBERO-Object
shortcut? Open-loop activation patching with image sources (official pi05_libero, phase30 frames).

Frames: phase39_render.py output — A's own pre-grasp policy calls (self baseline os<a>, replayed exactly) and, at
the same robot pose, the agentview / wrist images of every other layout c.

Experiment av (item 1, agentview routing). Target T = (A agentview, A wrist, A instruction). Sources:
  av_c   = (layout c agentview, A wrist, A instruction)   — only the agentview input differs
  both_c = (layout c agentview, layout c wrist, A instruction)
for c in the B layouts of A's follow / shortcut pairs. Conditions (all on source av_c unless named):
  res_<r>_s<s>   the residual of region r entering VLM layer s is the source's, kept to the end (no revert);
                 r ∈ cam1 (agentview) s=0..17 · cam2 (wrist) s=1..17 · text (instruction + state prompt) s=1..17
                 (cam2 / text are the same input in T and av_c: s=0 would change nothing)
  kv_<r>[_L<a>-<b>]  the action expert reads the source's keys/values at region r (all layers or a..b)
  both:kv_<r>    the same on source both_c
Experiment sc (item 2, the shortcut). Pairs: Object shortcut (11) and follow (10) pairs (a, b) of phase30.
Target T = (A agentview, A wrist, B instruction) — in a shortcut pair the policy still does A here. Sources:
  both = (layout b agentview, layout b wrist, B instruction) — B's own task at A's robot pose (policy does B)
  av   = (layout b agentview, A wrist, B instruction)
Conditions: res_<r>_s<s> for r ∈ instr (the instruction tokens) · cam1 · cam2 · text, and kv_<r>[...], on both
sources (instr / text start at s=1; cam2 on source av starts at s=1).

Score per (frame, source, condition): proj = ⟨a_X − a_T, a_S − a_T⟩ / ‖a_S − a_T‖² on the normalised 50 × 7 chunk
(0 = the target's action, 1 = the source's). Also ‖a_S − a_T‖, and in sc ‖a_T − a_self‖ / ‖a_S − a_self‖ with
a_self = (A images, A instruction). One noise per frame (same as phase26), shared by every row.

Usage: python phase39_screen.py run --root <phase30> --frames <phase39/frames> --out <dir> --gpu 1 --exp av,sc
       python phase39_screen.py summarize --out <dir>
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

N_LAYERS = 18
CAM = {"cam1": (0, 256), "cam2": (256, 512)}
WINDOWS = [(0, 7), (8, 15), (16, 17)]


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
    from common import load_policy, load_tokenizer
    from patch_hooks import _instr_mask
    from phase11_listen import listen_tools

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    pairs = pd.read_csv(root / "pairs.csv").set_index("id")
    bp = pd.read_csv(root / "baseline_pairs.csv").set_index("id")
    obj = bp[(bp.suite == "libero_object") & bp.pair_class.isin(["shortcut", "follow"])]
    sc_pairs = [(pid, int(r.a), int(r.b), r.pair_class) for pid, r in obj.iterrows()]
    instr = {int(r.a): r.instr_a for _, r in pairs[pairs.suite == "libero_object"].iterrows()}
    exps = args.exp.split(",")
    tk = load_tokenizer()

    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)
        policy, pre, *_ = load_policy("pi05", args.checkpoint, "libero_goal", 5, "cuda")
        model = policy.model
        lm = model.paligemma_with_expert.paligemma.model.language_model
        prefix, sample, _ = listen_tools(policy)
        nshape = (model.config.chunk_size, model.config.max_action_dim)

        def ob_for(rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]]) -> dict:
            def t(x: np.ndarray) -> Any:
                return torch.from_numpy(x).permute(2, 0, 1).float().div(255)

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
                for r, (s, pos) in enumerate(hk["rows"]):
                    if s == L:
                        h[r, pos] = hk["recS"][L][0, pos].to(h.dtype)
                if "hidden_states" in kwargs:
                    return args_, {**kwargs, "hidden_states": h}
                return (h, *args_[1:]), kwargs

            return hook

        handles = [lm.layers[L].register_forward_pre_hook(pre_hook(L), with_kwargs=True) for L in range(N_LAYERS)]

        def sample_rows(pad: Any, layers: list, noise: Any) -> Any:
            return sample(pad, layers, noise.expand(pad.shape[0], -1, -1))

        def kv_mix(cT: list, cS: list, specs: list[tuple[Any, list[int] | None]], pad: Any) -> tuple[Any, list]:
            n = len(specs)
            outl = []
            for L, ((kT, vT, sw), (kS, vS, _)) in enumerate(zip(cT, cS, strict=True)):
                m = torch.zeros(n, 1, kT.shape[2], 1, dtype=torch.bool, device=kT.device)
                for r, (pos, lays) in enumerate(specs):
                    if lays is None or L in lays:
                        m[r, 0, :, 0] = pos
                outl.append((torch.where(m, kS[:1].expand(n, -1, -1, -1), kT[:1].expand(n, -1, -1, -1)),
                             torch.where(m, vS[:1].expand(n, -1, -1, -1), vT[:1].expand(n, -1, -1, -1)), sw))
            return pad[:1].expand(n, -1), outl

        def screen(T: tuple, S: tuple, res_regions: list[tuple[str, int]], kv_regions: list[str], noise: Any,
                   tag: str) -> tuple[dict[str, float], dict[str, Any]]:
            """T, S: (image, image2, state, instruction). Returns {cond: proj}, info."""
            with torch.inference_mode():
                hk["mode"] = "record"
                obS = ob_for([S])
                padS, cS, tokS, mS = prefix(obS)
                recS = {L: rec[L] for L in rec}
                rec.clear()
                hk["mode"] = None
                obT = ob_for([T])
                padT, cT, tokT, mT = prefix(obT)
                assert bool((mT == mS).all()) and bool((padT == padS).all()), "target / source token layout differs"
                aT = sample_rows(padT, cT, noise)[0]
                aS = sample_rows(padS, cS, noise)[0]
                d = aS - aT
                dn2 = float((d * d).sum())
                lp, lt = padT.shape[1], tokT.shape[1]
                off = lp - lt
                pos = {nm: torch.zeros(lp, dtype=torch.bool, device=padT.device) for nm in ("cam1", "cam2", "text",
                                                                                          "instr", "img")}
                for nm, (p0, p1) in CAM.items():
                    pos[nm][p0:p1] = True
                pos["img"][: CAM["cam2"][1]] = True
                pos["text"][off:] = mT[0].bool()
                pos["instr"][off:] = _instr_mask(tk, tokT.cpu(), mT.cpu())[0].to(padT.device)
                out: dict[str, Any] = {}

                def score(x: Any) -> list[float]:
                    return [float(((xi - aT) * d).sum()) / max(dn2, 1e-12) for xi in x]

                # residual rows
                rows = [(s, pos[r], f"res_{r}_s{s}") for r, s0 in res_regions for s in range(s0, N_LAYERS)]
                for c0 in range(0, len(rows), args.chunk):
                    ch = rows[c0 : c0 + args.chunk]
                    hk.update(mode="patch", rows=[(s, p) for s, p, _ in ch], recS=recS)
                    pp, ll, _, _ = prefix(ob_for([T] * len(ch)))
                    hk["mode"] = None
                    for (_, _, nm), v in zip(ch, score(sample_rows(pp, ll, noise)), strict=True):
                        out[nm] = v
                # kv rows
                specs = []
                for r in kv_regions:
                    specs.append((pos[r], None, f"kv_{r}"))
                    if r in ("cam1", "cam2", "img"):
                        specs += [(pos[r], list(range(a, b + 1)), f"kv_{r}_L{a}-{b}") for a, b in WINDOWS]
                if specs:
                    pk, lk = kv_mix(cT, cS, [(p, la) for p, la, _ in specs], padT)
                    for (_, _, nm), v in zip(specs, score(sample_rows(pk, lk, noise)), strict=True):
                        out[nm] = v
                info = {"dist": float(dn2) ** 0.5, "aT": aT, "aS": aS}
                if tag == "check":  # all-from-S by residual at s=0 over every position = S itself
                    allp = torch.ones(lp, dtype=torch.bool, device=padT.device)
                    hk.update(mode="patch", rows=[(0, allp)], recS=recS)
                    pp, ll, _, _ = prefix(ob_for([T]))
                    hk["mode"] = None
                    info["res_all_s0"] = score(sample_rows(pp, ll, noise))[0]
                    pk, lk = kv_mix(cT, cS, [(allp, None)], padT)
                    info["kv_all"] = score(sample_rows(pk, lk, noise))[0]
                    info["none"] = score(sample_rows(padT, cT, noise))[0]
                return out, info

        files = sorted(fdir.glob("a*_i*.npz"))
        if args.limit_files:
            files = files[: args.limit_files]
        checks: list[dict] = []
        for f in files:
            a, i = (int(x[1:]) for x in f.stem.split("_"))
            fo = out / f"{f.stem}.csv.gz"
            if fo.exists():
                continue
            z = np.load(f)
            ks = pick_calls(len(z["t"]), args.calls)
            rows_out: list[dict] = []
            t0 = time.time()
            for k in ks:
                ep_key = 87000 + 1000 + 10 * a + i
                noise = noise_for(np.array([ep_key]), np.array([int(z["call"][k])]), nshape, 0).cuda()
                imA, im2A, st = z["imageA"][k], z["image2A"][k], z["state"][k]
                base = dict(a=a, init=i, call=int(z["call"][k]), t=int(z["t"][k]))
                if "av" in exps:
                    cs = sorted({b for _, aa, b, _ in sc_pairs if aa == a})
                    for c in cs:
                        T = (imA, im2A, st, instr[a])
                        S = (z[f"image_c{c}"][k], im2A, st, instr[a])
                        tag = "check" if not checks else ""
                        res, info = screen(T, S, [("cam1", 0), ("cam2", 1), ("text", 1)], ["cam1", "cam2", "text"],
                                           noise, tag)
                        if tag:
                            checks.append({"file": f.stem, "k": k, "c": c, **{kk: v for kk, v in info.items()
                                                                               if kk not in ("aT", "aS")}})
                            log(f"check: {checks[-1]}")
                        for cond, v in res.items():
                            rows_out.append(dict(base, exp="av", c=c, source="av", cond=cond, proj=v, dist=info["dist"]))
                        S2 = (z[f"image_c{c}"][k], z[f"image2_c{c}"][k], st, instr[a])
                        res2, info2 = screen(T, S2, [], ["cam1", "cam2", "text"], noise, "")
                        for cond, v in res2.items():
                            rows_out.append(dict(base, exp="av", c=c, source="both", cond=cond, proj=v,
                                                 dist=info2["dist"]))
                if "sc" in exps:
                    with torch.inference_mode():
                        pS, cS_, *_ = prefix(ob_for([(imA, im2A, st, instr[a])]))
                        a_self = sample_rows(pS, cS_, noise)[0]
                    for pid, aa, b, cls in sc_pairs:
                        if aa != a:
                            continue
                        T = (imA, im2A, st, instr[b])
                        for src, S, regs in (
                                ("both", (z[f"image_c{b}"][k], z[f"image2_c{b}"][k], st, instr[b]),
                                 [("instr", 1), ("cam1", 0), ("cam2", 0), ("text", 1)]),
                                ("av", (z[f"image_c{b}"][k], im2A, st, instr[b]),
                                 [("instr", 1), ("cam1", 0), ("cam2", 1), ("text", 1)])):
                            res, info = screen(T, S, regs, ["cam1", "cam2", "img", "text"], noise, "")
                            dT = float((info["aT"] - a_self).norm())
                            dS = float((info["aS"] - a_self).norm())
                            for cond, v in res.items():
                                rows_out.append(dict(base, exp="sc", pair=pid, cls=cls, b=b, source=src, cond=cond,
                                                     proj=v, dist=info["dist"], dT_self=dT, dS_self=dS))
            pd.DataFrame(rows_out).to_csv(fo, index=False)
            log(f"{f.stem}: {len(ks)} calls, {len(rows_out)} rows, {time.time() - t0:.0f}s")
        if checks:
            (out / "checks.json").write_text(json.dumps(checks, indent=1))
        for h in handles:
            h.remove()


def summarize(args: argparse.Namespace) -> None:
    out = Path(args.out)
    df = pd.concat([pd.read_csv(f) for f in sorted(out.glob("a*_i*.csv.gz"))], ignore_index=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    if (av := df[df.exp == "av"]).size:
        g = av.groupby(["source", "a", "c", "cond"]).proj.median().groupby(["source", "cond"]).median().unstack(0)
        print("== av: per (A, layout c) median, then median over (A, c)")
        print(g.round(3).to_string())
        print("dist ‖a_S − a_T‖ median:", av.groupby("source").dist.median().round(3).to_dict())
    if (sc := df[df.exp == "sc"]).size:
        for cls in ("shortcut", "follow"):
            s = sc[sc.cls == cls]
            if not s.size:
                continue
            g = s.groupby(["source", "pair", "cond"]).proj.median().groupby(["source", "cond"]).median().unstack(0)
            print(f"== sc {cls} ({s.pair.nunique()} pairs): per pair median, then median over pairs")
            print(g.round(3).to_string())
            print("dist / dT_self / dS_self median:",
                  s.groupby("source")[["dist", "dT_self", "dS_self"]].median().round(3).to_dict())


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--root", required=True)
    r.add_argument("--frames", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--gpu", type=int, required=True)
    r.add_argument("--exp", default="av,sc")
    r.add_argument("--checkpoint", default="openpi:pi05_libero")
    r.add_argument("--calls", type=int, default=4, help="pre-grasp calls per episode (spread); 0 = all")
    r.add_argument("--chunk", type=int, default=24)
    r.add_argument("--limit-files", type=int, default=0)
    s = sp.add_parser("summarize")
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else summarize(a)


if __name__ == "__main__":
    main()
