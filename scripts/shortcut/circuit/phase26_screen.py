"""Circuit tracing T087 (stage 26), step 2: open-loop screening of every pair × patch condition.

On recorded policy calls of A's own rollouts (the self baselines gs<a> / os<a>, scene A, instruction A) the deployed
sampler is run with one noise per frame shared by every condition, for the A instruction, each B instruction of the
pairs with that A, and hybrids. Per (frame, pair, condition) the score is
  proj = ⟨a_X − a_A, a_B − a_A⟩ / ‖a_B − a_A‖²     (0 = acts like A, 1 = acts like the B instruction)
on the normalised 50 × 7 action chunk. Conditions:
  kv regions, every layer       cam1 · cam2 · img · text (B's text padding mask) · word · instr (same token count only)
  kv layer sweeps               cam2 / img with layers ≥ l and ≤ l (l = 0..17)
  key / value                   k-only and v-only at img and at cam2, every layer
  denoising steps               B's whole cache (kv all) or cam2 × every layer, read only at steps 0–4 or 5–9
  item 2 mode (--windows l0)    instead of all the above: cam2 / img kv over every layer window [a, b] with a >= l0,
                                every layer but one, and the --loo-window window but one
  denoising-step mode (--steps-mode, T093 item 2): instead of all the above, B's keys/values (all · img · cam2,
                                every layer) read by the action expert only at denoising step k, at steps 0..k,
                                or at steps k..9 (k = 0..9); the other steps read A's
  residual windows (item 4)     same token count only: the instruction tokens' residual entering layer s is B's
                                and from layer e+1 on A's again (e = 17: never reverted), every 0 ≤ s ≤ e ≤ 17;
                                the action expert's text keys/values stay A's (pin). word sweep (e = 17) too.
Frames: per A, inits 0..n-1 of the self baseline; up to --calls-pre calls before the first grasp and --calls-post
calls while something is held, all before A's goal is reached (spread evenly).

Usage: python phase26_screen.py run --root <phase26 root> --gpu 2 [--suites libero_goal,libero_object]
                                    [--inits 5] [--resid] [--limit-a 1 --limit-frames 2]
       python phase26_screen.py summarize --root <phase26 root>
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
CAM = {"cam1": (0, 256), "cam2": (256, 512), "img": (0, 768)}


def frames_for(root: Path, suite: str, a: int, inits: int, n_pre: int, n_post: int) -> list[dict]:
    sid = ("gs" if suite == "libero_goal" else "os") + str(a)
    bd = root / "baseline" / sid
    eps = {json.loads(x)["init_idx"]: json.loads(x) for x in (bd / "episodes.jsonl").read_text().splitlines()}
    out = []
    for i in range(inits):
        if i not in eps:
            continue
        e = eps[i]
        tag = f"task{a:02d}/custom_{sid}_init{i:02d}.npz"
        wire = np.load(bd / "wire" / suite / tag)
        steps = np.load(bd / "steps" / suite / tag)
        held = [bool(x) for x in steps["grasped"]]
        t_goal = e.get("t_new") or len(held)
        calls = []
        for c, t in enumerate(wire["t"].tolist()):
            if t >= t_goal:
                break
            calls.append((c, t, held[t - 1] if t > 0 else False))

        def spread(xs: list, n: int) -> list:
            if len(xs) <= n:
                return xs
            return [xs[int(round(j * (len(xs) - 1) / max(n - 1, 1)))] for j in range(n)]

        first_grasp = next((k for k, x in enumerate(calls) if x[2]), len(calls))
        pre = spread(calls[:first_grasp], n_pre)
        post = spread([x for x in calls[first_grasp:] if x[2]], n_post)
        for c, t, h in pre + post:
            out.append(dict(suite=suite, a=a, init=i, call=c, t=t, held=h, phase="post" if h else "pre",
                            wire=str(bd / "wire" / suite / tag), ep_key=87000 + (0 if suite == "libero_goal"
                                                                                 else 1000) + 10 * a + i))
    return out


def run(args: argparse.Namespace) -> None:
    root = Path(args.root)
    out = root / args.out_name
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    from transformers.cache_utils import DynamicCache

    from collect import gpu_lock, noise_for, resolve_model
    from common import load_policy, load_tokenizer
    from lerobot.policies.common.flow_matching import euler_integrate
    from patch_hooks import _instr_mask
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
    tk = load_tokenizer()
    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)  # GPU 2: explicit instruction for this task
        if args.checkpoint:  # T090: e.g. openpi:pi05_libero (its own 10-step chunk; replan 5)
            policy, pre, *_ = load_policy("pi05", args.checkpoint, "libero_goal", 5, "cuda")
        else:
            m = resolve_model("pi05lib", Path("/outputs/VLA-shortcut-exps"))
            policy, pre, *_ = load_policy("pi05", m["ckpt"], "libero_goal", 10, "cuda", m["adapter"])
        model = policy.model
        lm = model.paligemma_with_expert.paligemma.model.language_model
        prefix, sample, _ = listen_tools(policy)
        nshape = (model.config.chunk_size, model.config.max_action_dim)
        nsteps = model.config.num_inference_steps

        def batch_for(d: Any, c: int, sents: list[str]) -> dict:
            n = len(sents)
            img = torch.from_numpy(d["image"][c]).permute(2, 0, 1).float().div(255)
            img2 = torch.from_numpy(d["image2"][c]).permute(2, 0, 1).float().div(255)
            st = torch.from_numpy(d["state"][c]).float()
            return pre({"observation.images.image": img[None].repeat(n, 1, 1, 1),
                        "observation.images.image2": img2[None].repeat(n, 1, 1, 1),
                        "observation.state": st[None].repeat(n, 1), "task": list(sents)})

        rec: dict[int, Any] = {}
        hk: dict[str, Any] = {"mode": None}

        def pre_hook(L: int) -> Any:
            def hook(_m: Any, args_: tuple, kwargs: dict) -> Any:
                h = kwargs["hidden_states"] if "hidden_states" in kwargs else args_[0]
                if hk["mode"] == "record":
                    rec[L] = h.detach().clone()
                    return None
                if hk["mode"] != "patch":
                    return None
                h = h.clone()
                P = hk["pos"]  # (Lp,) bool
                for r, (s, e) in enumerate(hk["win"]):
                    if s == L:
                        h[r, P] = hk["recB"][L][r % hk["recB"][L].shape[0], P].to(h.dtype)
                    if e + 1 == L:
                        h[r, P] = hk["recA"][L][0, P].to(h.dtype)
                if "hidden_states" in kwargs:
                    return args_, {**kwargs, "hidden_states": h}
                return (h, *args_[1:]), kwargs

            return hook

        handles = [lm.layers[L].register_forward_pre_hook(pre_hook(L), with_kwargs=True) for L in range(N_LAYERS)]

        def sample_b(pad: Any, layers: list, noise: Any, chunk: int = 48) -> Any:
            outs = []
            for i in range(0, pad.shape[0], chunk):
                sl = slice(i, i + chunk)
                outs.append(sample(pad[sl], [(k[sl], v[sl], sw) for k, v, sw in layers],
                                   noise.expand(pad[sl].shape[0], -1, -1)))
            return torch.cat(outs)

        def sample_steps(padP: Any, LP: list, padQ: Any, LQ: list, noise: Any, steps: set, chunk: int = 48) -> Any:
            """rows read cache P at denoising steps in `steps`, cache Q at the others."""
            outs = []
            for i in range(0, padP.shape[0], chunk):
                sl = slice(i, i + chunk)
                cP = DynamicCache(tuple((k[sl], v[sl], sw) for k, v, sw in LP))
                cQ = DynamicCache(tuple((k[sl], v[sl], sw) for k, v, sw in LQ))
                kk = [0]

                def f(x: Any, t: Any, cP: Any = cP, cQ: Any = cQ, kk: list = kk, sl: slice = sl) -> Any:
                    use = kk[0] in steps
                    kk[0] += 1
                    return model.denoise_step(prefix_pad_masks=(padP if use else padQ)[sl],
                                              past_key_values=cP if use else cQ, x_t=x, timestep=t)

                n = padP[sl].shape[0]
                a_ = euler_integrate(f, noise.expand(n, -1, -1), nsteps, precompute_times=model.precompute_denoise_times)
                outs.append(a_[:, :, :7].float())
            return torch.cat(outs)

        def hyb(P: tuple, specs: list[tuple[int, int, Any, Any, str, bool]]) -> tuple[Any, list]:
            """rows: base i's cache with source j's keys and/or values at positions pos (Lp bool) of layers lays.
            part = 'kv' | 'k' | 'v'; text_pad: the row takes j's padding mask (text from j)."""
            pad, layers = P[0], P[1]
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
            instr_a = prs[0]["instr_a"]
            sents = [instr_a] + [p["instr_b"] for p in prs]
            log(f"{suite} A={a} ({instr_a}): {len(prs)} pairs, {len(frames)} frames")
            rows: list[dict] = []
            t0 = time.time()
            for fi, fr in enumerate(frames):
                d = np.load(fr["wire"])
                noise = noise_for(np.array([fr["ep_key"]]), np.array([fr["call"]]), nshape, 0).cuda()
                with torch.inference_mode():
                    ob = batch_for(d, fr["call"], sents)
                    pad, layers, tokens, masks = prefix(ob)
                    P = (pad, layers)
                    acts = sample_b(pad, layers, noise)
                    lp, lt = pad.shape[1], tokens.shape[1]
                    off = lp - lt
                    imask = _instr_mask(tk, tokens.cpu(), masks.cpu()).to(pad.device)
                    txt = torch.zeros(lp, dtype=torch.bool, device=pad.device)
                    txt[off:] = True
                    specs, keys = [], []
                    step_rows = []
                    for jb, p in enumerate(prs, start=1):
                        eq = bool((masks[0] == masks[jb]).all())
                        regs = {nm: torch.zeros(lp, dtype=torch.bool, device=pad.device) for nm in CAM}
                        for nm, (p0, p1) in CAM.items():
                            regs[nm][p0:min(p1, off)] = True
                        if args.steps_mode:  # T093 item 2: only the denoising-step conditions below
                            regs["all"] = pad[0] | pad[jb]
                            step_rows.append((jb, p["id"], regs))
                            continue
                        if args.windows >= 0:  # item 2: contiguous layer windows and leave-one-out (cam2, img)
                            w0, w1 = (int(x) for x in args.loo_window.split("-"))
                            for nm in ("cam2", "img"):
                                lay_sets = {f"kv_{nm}": None}
                                for l0 in range(args.windows, N_LAYERS):
                                    for l1 in range(l0, N_LAYERS):
                                        lay_sets[f"kv_{nm}_L{l0}-{l1}"] = list(range(l0, l1 + 1))
                                for L in range(N_LAYERS):
                                    lay_sets[f"kv_{nm}_no{L}"] = [x for x in range(N_LAYERS) if x != L]
                                for L in range(w0, w1 + 1):
                                    lay_sets[f"kv_{nm}_L{w0}-{w1}_no{L}"] = [x for x in range(w0, w1 + 1) if x != L]
                                for key, lays in lay_sets.items():
                                    specs.append((0, jb, lays, regs[nm], "kv", False))
                                    keys.append((p["id"], key))
                            continue
                        regs["text"] = txt & (pad[0] | pad[jb])
                        for nm, pos in regs.items():
                            specs.append((0, jb, None, pos, "kv", nm == "text"))
                            keys.append((p["id"], f"kv_{nm}"))
                        if eq:
                            word = torch.zeros(lp, dtype=torch.bool, device=pad.device)
                            word[off:] = (tokens[0] != tokens[jb]) & masks[0].bool()
                            ins = torch.zeros_like(word)
                            ins[off:] = imask[0]
                            for nm, pos in (("word", word), ("instr", ins)):
                                specs.append((0, jb, None, pos, "kv", False))
                                keys.append((p["id"], f"kv_{nm}"))
                        for nm in ("cam2", "img"):
                            for L in range(N_LAYERS):
                                specs.append((0, jb, list(range(L, N_LAYERS)), regs[nm], "kv", False))
                                keys.append((p["id"], f"kv_{nm}_ge{L}"))
                                specs.append((0, jb, list(range(L + 1)), regs[nm], "kv", False))
                                keys.append((p["id"], f"kv_{nm}_le{L}"))
                            for part in ("k", "v"):
                                specs.append((0, jb, None, regs[nm], part, False))
                                keys.append((p["id"], f"{part}_{nm}"))
                        step_rows.append((jb, p["id"], regs))
                    H = torch.cat([sample_b(*hyb(P, specs[i : i + 48]), noise)  # 48 hybrid caches at a time
                                   for i in range(0, len(specs), 48)]) if specs else None
                    # denoising-step conditions: B's whole cache, or cam2 × every layer, at steps 0–4 / 5–9
                    S = {}
                    allpos = pad[0].clone() | True
                    if args.steps_mode:
                        step_sets = [(f"s{k}", {k}) for k in range(nsteps)] + \
                            [(f"s0-{k}", set(range(k + 1))) for k in range(1, nsteps)] + \
                            [(f"s{k}-{nsteps - 1}", set(range(k, nsteps))) for k in range(1, nsteps - 1)]
                        step_regions = ("all", "img", "cam2")
                    else:
                        step_sets = [("s0-4", set(range(5))), ("s5-9", set(range(5, 10)))]
                        step_regions = ("all", "cam2")
                    for nm_steps, stp in (step_sets if step_rows else ()):
                        base = hyb(P, [(0, 0, None, allpos, "kv", False)] * len(step_rows))
                        for tag in step_regions:
                            sp = [(0, jb, None, allpos if tag == "all" else rg[tag], "kv", tag == "all")
                                  for jb, _, rg in step_rows]
                            hp = hyb(P, sp)
                            x = sample_steps(hp[0], hp[1], base[0], base[1], noise, stp)
                            for r, (_, pid, _) in enumerate(step_rows):
                                S[(pid, f"kv_{tag}_{nm_steps}")] = x[r]
                    # residual windows on the instruction tokens (same token count only), text KV pinned to A
                    R = {}
                    eq_rows = [(jb, p["id"]) for jb, p in enumerate(prs, start=1)
                               if bool((masks[0] == masks[jb]).all())]
                    if args.resid and eq_rows:
                        hk["mode"] = "record"
                        prefix(batch_for(d, fr["call"], [sents[0]]))
                        recA = dict(rec)
                        prefix(batch_for(d, fr["call"], [sents[jb] for jb, _ in eq_rows]))
                        recB_all = dict(rec)
                        rec.clear()
                        hk["mode"] = None
                        ins = torch.zeros(lp, dtype=torch.bool, device=pad.device)
                        ins[off:] = imask[0]
                        word_of = {}
                        for jb, pid in eq_rows:
                            w = torch.zeros(lp, dtype=torch.bool, device=pad.device)
                            w[off:] = (tokens[0] != tokens[jb]) & masks[0].bool()
                            word_of[pid] = w
                        wins = [(s, e) for s in range(N_LAYERS) for e in range(s, N_LAYERS)]
                        for k_, (jb, pid) in enumerate(eq_rows):
                            hk["recA"] = recA
                            hk["recB"] = {L: recB_all[L][k_ : k_ + 1] for L in recB_all}
                            for region, pos, wl in (("instr", ins, wins),
                                                    ("word", word_of[pid], [(s, 17) for s in range(N_LAYERS)])):
                                for c0 in range(0, len(wl), args.resid_chunk):
                                    wch = wl[c0 : c0 + args.resid_chunk]
                                    hk.update(mode="patch", pos=pos, win=wch)
                                    pp, ll, _, _ = prefix(batch_for(d, fr["call"], [sents[0]] * len(wch)))
                                    hk["mode"] = None
                                    # pin: the action expert reads A's text keys/values
                                    ll = [(torch.where(txt[None, None, :, None], kA[:1], k), torch.where(
                                        txt[None, None, :, None], vA[:1], v), sw)
                                        for (k, v, sw), (kA, vA, _) in zip(ll, layers)]
                                    x = sample_b(pp, ll, noise)
                                    for r, (s, e) in enumerate(wch):
                                        R[(pid, f"res_{region}_s{s}_e{e}")] = x[r]
                if fi == 0:  # checks (bf16 batches of other sizes differ slightly, T076: ~0.004)
                    with torch.inference_mode():
                        ck = {"all_from_B_vs_B": float((sample_b(*hyb(P, [(0, 1, None, allpos, "kv", True)]),
                                                                   noise)[0] - acts[1]).abs().max())}
                        hp = hyb(P, [(0, 1, None, allpos, "kv", True)])
                        base1 = hyb(P, [(0, 0, None, allpos, "kv", False)])
                        x = sample_steps(hp[0], hp[1], base1[0], base1[1], noise, set(range(10)))
                        ck["steps_all_vs_B"] = float((x[0] - acts[1]).abs().max())
                        x = sample_steps(hp[0], hp[1], base1[0], base1[1], noise, set())
                        ck["steps_none_vs_A"] = float((x[0] - acts[0]).abs().max())
                        if args.resid and eq_rows:
                            jb, pid = eq_rows[0]
                            hk.update(mode="patch", pos=ins, win=[(0, 17)], recA=recA,
                                      recB={L: recB_all[L][0:1] for L in recB_all})
                            pp, ll, _, _ = prefix(batch_for(d, fr["call"], [sents[0]]))
                            hk["mode"] = None
                            ck["res_instr_s0_e17_nopin_vs_B"] = float((sample_b(pp, ll, noise)[0]
                                                                       - acts[jb]).abs().max())
                    ck["scale_B_minus_A"] = float((acts[1] - acts[0]).abs().max())
                    (out / f"{suite}_a{a}_checks.json").write_text(json.dumps(ck, indent=1))
                    log(f"  checks {ck}")
                A_ = acts.reshape(len(sents), -1).double().cpu().numpy()
                aA = A_[0]
                allx = {**({k: H[i] for i, k in enumerate(keys)} if H is not None else {}), **S, **R}
                for jb, p in enumerate(prs, start=1):
                    ax = A_[jb] - aA
                    aa = float(ax @ ax)
                    base_row = dict(pair=p["id"], suite=suite, a=a, init=fr["init"], call=fr["call"], t=fr["t"],
                                    phase=fr["phase"], rel=float(np.sqrt(aa) / np.linalg.norm(aA)))
                    for (pid, cond), x in allx.items():
                        if pid != p["id"]:
                            continue
                        xv = x.reshape(-1).double().cpu().numpy() - aA
                        rows.append(dict(base_row, cond=cond, proj=float(xv @ ax) / max(aa, 1e-12)))
                if fi == 0:
                    log(f"  frame 0: {len(allx)} conditions, {time.time() - t0:.1f}s")
            pd.DataFrame(rows).to_csv(fo, index=False)
            log(f"  wrote {fo.name}: {len(rows)} rows, {time.time() - t0:.0f}s")
        for h in handles:
            h.remove()
    summarize(args)


def summarize(args: argparse.Namespace) -> None:
    root = Path(args.root)
    files = sorted((root / args.out_name).glob("libero_*_a*.csv"))
    if not files:
        print("no screen files")
        return
    df = pd.concat([pd.read_csv(f) for f in files])
    g = df.groupby(["pair", "cond"]).proj
    s = pd.DataFrame({"median": g.median(), "mean": g.mean(), "n": g.size()}).reset_index()
    s.to_csv(root / f"{args.out_name}_summary.csv", index=False)
    gp = df.groupby(["pair", "phase", "cond"]).proj.median().unstack("phase").reset_index()
    gp.to_csv(root / f"{args.out_name}_by_phase.csv", index=False)
    print(s.groupby("cond")["median"].median().sort_values().to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "summarize"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--suites", default="libero_goal,libero_object")
    ap.add_argument("--inits", type=int, default=5)
    ap.add_argument("--calls-pre", type=int, default=2)
    ap.add_argument("--calls-post", type=int, default=2)
    ap.add_argument("--resid", action="store_true", help="residual-window conditions (same token count pairs)")
    ap.add_argument("--resid-chunk", type=int, default=24)
    ap.add_argument("--windows", type=int, default=-1,
                    help="item 2 mode (>= 0): only cam2 / img kv over contiguous layer windows starting at >= this "
                         "layer, leave-one-out of every layer, and leave-one-out inside --loo-window")
    ap.add_argument("--loo-window", default="9-14")
    ap.add_argument("--steps-mode", action="store_true", help="T093 item 2: denoising-step conditions only")
    ap.add_argument("--pair-ids", default="", help="only these pair ids")
    ap.add_argument("--out-name", default="screen", help="output folder under the root (smoke: screen_smoke)")
    ap.add_argument("--limit-a", type=int, default=0)
    ap.add_argument("--limit-frames", type=int, default=0)
    ap.add_argument("--checkpoint", default=None, help="T090: e.g. openpi:pi05_libero (default: pi05lib)")
    a = ap.parse_args()
    {"run": run, "summarize": summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
