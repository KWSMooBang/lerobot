"""Circuit tracing T104 (stage 42): inside the VLM, does the instruction reach the wrist image tokens directly
(text → wrist) or through the agentview tokens (text → agentview → wrist)? Open-loop, official pi05_libero.

Background (T091 / T100 / T101): the action expert reads the instruction almost only from the wrist image tokens'
keys/values (layers 8–15); the agentview information also reaches it through the wrist tokens. The VLM prefix is
bidirectional, so a wrist token can read the text tokens itself or read agentview tokens that read the text.

Frames: phase30 self rollouts of scene A (instruction a), pre-grasp policy calls (2 per init, inits 0–4); per pair
(a, b) the same frame is run with instruction a and with instruction b. Pairs: LIBERO-Goal goal20 (other task, same
scene) and LIBERO-Object follow (10) / shortcut (11) pairs (other target object).
Token groups: A = agentview (0:256), W = wrist (256:512), T = all text tokens (instruction, state, prompt words;
from 768, after the empty third camera slot, which is masked).

The VLM's attention is replaced by an equivalent eager implementation that can edit edges X←Y (queries in group X
reading keys/values of group Y) at chosen layers:
  cut  X←Y  the edge is removed (attention renormalised over the other keys)            — run for a and for b
  frz  X←Y  queries in X read group Y's keys/values from the instruction-a run (same images, so only the
            instruction-driven part of Y is held back); everything else is the b run      — run for b only
  e.g. frz W←A: the wrist can only get instruction b from the text directly; frz W←T: only through the agentview.
  frz W←T + W←A must leave the wrist exactly as in run a (check).
Measures per edited row r (reference: the unedited instruction-a row for frz rows, the matching cut-a row for cut
rows; Δ = row b − row a, all in the same batch so that the numerics match):
  representation  proj = ⟨Δ_r, Δ⟩ / ‖Δ‖², Δ = X(b) − X(a) without edits, over the tokens × dims of a group, for
                  the residual after each layer (h), the cache keys (k) and values (v) of each layer
  action          proj on the first 10 × 7 normalised actions (chunk executed), with the expert reading the whole
                  edited cache ("full") or only its wrist keys/values (rest from the reference: "wrist")
  damage (cut)    ‖X(a_cut) − X(a)‖ / ‖Δ‖ — how much the cut alone moves things, against the instruction effect
Observational (base runs, no edits): per layer, the change of the attention output of W (and A) queries split
exactly by the key group read (Σ over keys of w·v, through o_proj), share_g = ⟨ΔO_g, ΔO⟩ / ‖ΔO‖²; attention mass
of W / A queries on each group; relative change ‖Δ‖ / ‖X(a)‖ per group and layer.

Usage: python phase42_route.py run --gpu 6 [--limit-pairs 1 --limit-frames 1]   (sc-layout venv)
       python phase42_route.py summarize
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

ROOT = Path("/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase30")
OUT = Path("/outputs/VLA-MI/circuit_tracing/phase42_route")
N_LAYERS = 18
GROUPS = ("A", "W", "T")
WINDOWS = [(0, 3), (4, 7), (8, 11), (12, 17)]
ALL = tuple(range(N_LAYERS))
H_EXEC = 10  # executed chunk length of pi05_libero


def conditions() -> tuple[dict[str, list], dict[str, list]]:
    """name -> [(layers, X, Y)] for cut (knockout) and frz (freeze to run a)."""
    ko: dict[str, list] = {"cut_WT": [(ALL, "W", "T")], "cut_AT": [(ALL, "A", "T")], "cut_WA": [(ALL, "W", "A")],
                           "cut_WT_WA": [(ALL, "W", "T"), (ALL, "W", "A")],
                           "cut_WT_AT": [(ALL, "W", "T"), (ALL, "A", "T")]}
    fz: dict[str, list] = {"frz_WT": [(ALL, "W", "T")], "frz_AT": [(ALL, "A", "T")], "frz_WA": [(ALL, "W", "A")],
                           "frz_WT_WA": [(ALL, "W", "T"), (ALL, "W", "A")],
                           "frz_WT_AT": [(ALL, "W", "T"), (ALL, "A", "T")]}
    for a, b in WINDOWS:
        lay = tuple(range(a, b + 1))
        ko[f"cut_WT_L{a}-{b}"] = [(lay, "W", "T")]
        ko[f"cut_AT_L{a}-{b}"] = [(lay, "A", "T")]
        fz[f"frz_WT_L{a}-{b}"] = [(lay, "W", "T")]
        fz[f"frz_WA_L{a}-{b}"] = [(lay, "W", "A")]
    return ko, fz


def select_pairs(limit: int) -> list[dict]:
    pairs = pd.read_csv(ROOT / "pairs.csv").set_index("id")
    bp = pd.read_csv(ROOT / "baseline_pairs.csv").set_index("id")
    goal = (ROOT / "goal20.txt").read_text().strip().split(",")
    out = [dict(id=g, suite="libero_goal", cls="goal_follow") for g in goal]
    obj = bp[(bp.suite == "libero_object") & bp.pair_class.isin(["follow", "shortcut"])]
    out += [dict(id=i, suite="libero_object", cls=f"object_{r.pair_class}") for i, r in obj.iterrows()]
    for d in out:
        r = pairs.loc[d["id"]]
        d.update(a=int(r.a), b=int(r.b), instr_a=r.instr_a, instr_b=r.instr_b)
    return out[:limit] if limit else out


def run(args: argparse.Namespace) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pairs").mkdir(exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    from transformers import AttentionInterface
    from transformers.cache_utils import DynamicCache

    from collect import gpu_lock, noise_for
    from common import load_policy
    from lerobot.policies.common.flow_matching import euler_integrate
    from lerobot.policies.common.vla_utils import make_att_2d_masks
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    from phase26_screen import frames_for

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    NEG = -2.3819763e38
    ST: dict[str, Any] = {"mode": None}

    def attend(module: Any, q: Any, k: Any, v: Any, scaling: float, allowed: Any, k2: Any = None, v2: Any = None,
               allowed2: Any = None) -> tuple[Any, Any]:
        lg = torch.matmul(q, k.transpose(2, 3)) * scaling  # (B, H, P, P); k (B, 1, P, d) broadcasts over heads
        al = allowed
        vv = v
        if k2 is not None:
            lg = torch.cat([lg, torch.matmul(q, k2.transpose(2, 3)) * scaling], -1)
            al = torch.cat([allowed, allowed2], -1)
            vv = torch.cat([v.expand(q.shape[0], -1, -1, -1), v2.expand(q.shape[0], -1, -1, -1)], 2)
        w = torch.softmax(lg.float().masked_fill(~al[:, None], NEG), -1).to(q.dtype)
        return torch.matmul(w, vv), w

    def edge_attn(module: Any, query: Any, key: Any, value: Any, attention_mask: Any, scaling: float = 1.0,
                  dropout: float = 0.0, **kw: Any) -> tuple[Any, Any]:
        from transformers.models.gemma.modeling_gemma import eager_attention_forward

        if ST["mode"] is None:
            return eager_attention_forward(module, query, key, value, attention_mask, scaling=scaling,
                                           dropout=dropout, **kw)
        L = module.layer_idx
        B, H, P, d = query.shape
        valid = ST["valid"]
        allowed = valid[:, :, None] & valid[:, None, :]
        if ST["mode"] == "base":  # rows 0 = instruction a, 1 = instruction b
            ST["kv_a"][L] = (key[:1].detach(), value[:1].detach())
            out, w = attend(module, query, key, value, scaling, allowed)
            vexp = value.expand(B, H, P, d)
            G = ST["G"]
            dec, mass = {}, {}
            for qg in ("W", "A"):
                qs = G[qg]
                for kg in GROUPS:
                    ks = G[kg]
                    o = torch.matmul(w[:, :, qs][..., ks], vexp[:, :, ks])  # (B, H, nq, d)
                    o = module.o_proj(o.transpose(1, 2).reshape(B, o.shape[2], H * d)).float()
                    dec[(qg, kg)] = o[1] - o[0]
                    mass[(qg, kg)] = float(w[0, :, qs][..., ks].float().sum(-1).mean())
            ST["dec"][L] = dec
            ST["mass"][L] = mass
            return out.transpose(1, 2).contiguous(), None
        cut, frz = ST["masks"][L]
        if cut is not None:
            allowed = allowed & ~cut
        if frz is None:
            out, _ = attend(module, query, key, value, scaling, allowed)
        else:
            ka, va = key[1:2], value[1:2]  # row 1 = instruction a, no edits (same layer, same batch)
            alt = frz & valid[1][None, None, :] & valid[:, :, None]
            out, _ = attend(module, query, key, value, scaling, allowed & ~frz, ka, va, alt)
        return out.transpose(1, 2).contiguous(), None

    AttentionInterface.register("edge", edge_attn)

    pair_list = select_pairs(args.limit_pairs)
    ko, fz = conditions()
    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)
        policy, pre, *_ = load_policy("pi05", args.checkpoint, "libero_goal", 5, "cuda")
        model = policy.model
        lm = model.paligemma_with_expert.paligemma.model.language_model
        nshape = (model.config.chunk_size, model.config.max_action_dim)
        hid: dict[int, Any] = {}

        def out_hook(L: int) -> Any:
            def hook(_m: Any, _a: Any, out: Any) -> None:
                if ST["mode"] is not None:
                    hid[L] = out[0] if isinstance(out, tuple) else out

            return hook

        handles = [lm.layers[L].register_forward_hook(out_hook(L)) for L in range(N_LAYERS)]

        def prefix(ob: dict, mode: str | None) -> tuple[Any, list]:
            images, img_masks = policy._preprocess_images(ob)
            states, state_masks = policy._prepare_memory_states(ob)
            tokens, masks = ob[OBS_LANGUAGE_TOKENS], ob[OBS_LANGUAGE_ATTENTION_MASK]
            embs, pad, att = model.embed_prefix(images, img_masks, tokens, masks, states, state_masks)
            assert not bool(att.any()), "prefix is not fully bidirectional"
            key = (pad.shape[1], pad.shape[1] - tokens.shape[1])  # (prefix length, first text position)
            if ST.get("P") != key:
                build_masks(*key)
            m4 = model._prepare_attention_masks_4d(
                make_att_2d_masks(pad, att), dtype=embs.dtype if model.use_typed_attention_masks else None)
            lm.config._attn_implementation = "edge"
            ST["mode"] = mode
            ST["valid"] = pad.bool()
            try:
                _, cache = model.paligemma_with_expert.forward(
                    attention_mask=m4, position_ids=torch.cumsum(pad, 1) - 1, past_key_values=None,
                    inputs_embeds=[embs, None], use_cache=True)
            finally:
                ST["mode"] = None
                lm.config._attn_implementation = "eager"
            return pad, [(k, v, sw) for k, v, sw in cache]

        def sample(pad: Any, layers: list, noise: Any, chunk: int = 48) -> Any:
            outs = []
            for i in range(0, pad.shape[0], chunk):
                sl = slice(i, i + chunk)
                cache = DynamicCache(tuple((k[sl], v[sl], sw) for k, v, sw in layers))
                n = pad[sl].shape[0]
                a_ = euler_integrate(lambda x, t, c=cache, s=sl: model.denoise_step(
                    prefix_pad_masks=pad[s], past_key_values=c, x_t=x, timestep=t),
                    noise.expand(n, -1, -1), model.config.num_inference_steps,
                    precompute_times=model.precompute_denoise_times)
                outs.append(a_[:, :, :7].float())
            return torch.cat(outs)

        def batch(d: Any, c: int, sents: list[str]) -> dict:
            n = len(sents)
            img = torch.from_numpy(d["image"][c]).permute(2, 0, 1).float().div(255)
            img2 = torch.from_numpy(d["image2"][c]).permute(2, 0, 1).float().div(255)
            st = torch.from_numpy(d["state"][c]).float()
            return pre({"observation.images.image": img[None].repeat(n, 1, 1, 1),
                        "observation.images.image2": img2[None].repeat(n, 1, 1, 1),
                        "observation.state": st[None].repeat(n, 1), "task": list(sents)})

        # edit batch: row 0 = instruction b, row 1 = instruction a (no edits; the references, computed in the same
        # batch so that numerics match), cut conditions as (b, a) row pairs, frz rows (b; frozen groups read row 1)
        rows: list[dict] = [dict(cond="none", kind="none", instr="b", edges=[], ref=1),
                            dict(cond="none_a", kind="none_a", instr="a", edges=[], ref=1)]
        for nm, edges in ko.items():
            rows.append(dict(cond=nm, kind="cut", instr="b", edges=edges, ref=len(rows) + 1))
            rows.append(dict(cond=nm, kind="cut_a", instr="a", edges=edges, ref=1))
        for nm, edges in fz.items():
            rows.append(dict(cond=nm, kind="frz", instr="b", edges=edges, ref=1))
        NR = len(rows)
        masks_built: dict[int, Any] = {}

        def build_masks(P: int, off: int) -> None:
            G = {"A": slice(0, 256), "W": slice(256, 512), "T": slice(off, P)}
            ST["G"] = G
            for L in range(N_LAYERS):
                cut = torch.zeros(NR, P, P, dtype=torch.bool, device="cuda")
                frz = torch.zeros_like(cut)
                for r, row in enumerate(rows):
                    for lays, X, Y in row["edges"]:
                        if L in lays:
                            (cut if row["kind"].startswith("cut") else frz)[r, G[X], G[Y]] = True
                masks_built[L] = (cut if cut.any() else None, frz if frz.any() else None)
            ST["masks"] = masks_built
            ST["P"] = (P, off)

        ref_idx = torch.tensor([r["ref"] for r in rows], device="cuda")
        is_b = [r["kind"] in ("none", "cut", "frz") for r in rows]
        bi = [i for i, f in enumerate(is_b) if f]

        def gproj(X: Any, m: Any) -> tuple[Any, Any, Any]:
            """X (NR, P, D) of the edit batch (row 0 = b, row 1 = a), m (P,) positions to use; per row and group:
            proj and cos of (X_r − X_ref(r)) on Δ = X_0 − X_1, and damage ‖X_r − X_1‖ / ‖Δ‖ (meaningful for cut_a)."""
            G = ST["G"]
            X = X.float() * m[None, :, None]
            D = X[0] - X[1]
            Xa = X[1]
            Dr = X - X[ref_idx]
            pr, cs, dm = [], [], []
            for g in GROUPS:
                s = G[g]
                dd = D[s]
                n2 = (dd * dd).sum().clamp(min=1e-12)
                x = Dr[:, s]
                pr.append((x * dd).sum((1, 2)) / n2)
                cs.append((x * dd).sum((1, 2)) / (n2.sqrt() * x.flatten(1).norm(dim=1).clamp(min=1e-12)))
                dm.append((X[:, s] - Xa[s]).flatten(1).norm(dim=1) / n2.sqrt())
            return torch.stack(pr, 1), torch.stack(cs, 1), torch.stack(dm, 1)

        def act_score(x: Any, xref: Any, d: Any) -> Any:
            e = (x - xref)[:, :H_EXEC]
            return (e * d[:H_EXEC]).sum((1, 2)) / (d[:H_EXEC] ** 2).sum().clamp(min=1e-12)

        checks: list[dict] = []
        for pi, pr in enumerate(pair_list):
            fo = OUT / "pairs" / f"{pr['id']}.npz"
            if fo.exists():
                continue
            t0 = time.time()
            frames = frames_for(ROOT, pr["suite"], pr["a"], 5, 2, 0)
            if args.limit_frames:
                frames = frames[: args.limit_frames]
            R: dict[str, list] = {k: [] for k in ("h_proj", "h_cos", "h_dmg", "v_proj", "v_cos", "v_dmg", "k_proj",
                                                   "k_cos", "act_full", "act_wrist", "act_full50", "dmg_act",
                                                   "base_wrist", "dist", "dec", "mass", "rel_h", "rel_v",
                                                   "check_h", "check_act", "frz_none_wrist", "check_eager")}
            wire: dict[str, Any] = {}
            for fr in frames:
                if fr["wire"] not in wire:
                    with np.load(fr["wire"]) as z:
                        wire[fr["wire"]] = {k: z[k] for k in ("image", "image2", "state")}
                d = wire[fr["wire"]]
                noise = noise_for(np.array([fr["ep_key"]]), np.array([fr["call"]]), nshape, 0).cuda()
                with torch.inference_mode():
                    # base: rows (a, b), records a's keys/values per layer and the decomposition
                    ST["kv_a"], ST["dec"], ST["mass"] = {}, {}, {}
                    obb = batch(d, fr["call"], [pr["instr_a"], pr["instr_b"]])
                    hid.clear()
                    padB, cB = prefix(obb, "base")
                    P = padB.shape[1]
                    hB = {L: hid[L].clone() for L in range(N_LAYERS)}
                    ST["valid_a"] = padB[0].bool()
                    aB = sample(padB, cB, noise)
                    dvec = aB[1] - aB[0]
                    if not checks and not R["check_eager"]:  # own attention == the model's eager attention
                        padX, cX = prefix(obb, None)
                        aX = sample(padX, cX, noise)
                        vm = padB.bool()[:, None, :, None]
                        R["check_eager"].append(max(float(((cX[L][1] - cB[L][1]) * vm).abs().max()) for L in
                                                    range(N_LAYERS)))
                        R["check_eager"].append(float((aX - aB).norm() / dvec.norm().clamp(min=1e-12)))
                    # expert reads b's wrist keys/values only (the known kv_cam2 effect)
                    W = torch.zeros(P, dtype=torch.bool, device="cuda")
                    W[256:512] = True
                    hyb = [(torch.where(W[None, None, :, None], k[1:2], k[:1]),
                            torch.where(W[None, None, :, None], v[1:2], v[:1]), sw) for k, v, sw in cB]
                    a_bw = sample(padB[:1], hyb, noise)[0]
                    # edits
                    sents = [pr["instr_b"] if r["instr"] == "b" else pr["instr_a"] for r in rows]
                    hid.clear()
                    padE, cE = prefix(batch(d, fr["call"], sents), "edit")
                    hE = {L: hid[L] for L in range(N_LAYERS)}
                    aE = sample(padE, cE, noise)
                    dvecE = aE[0] - aE[1]
                    # wrist-only readout: the reference row's cache with this row's wrist keys/values
                    padR = padE[ref_idx]
                    hw = [(torch.where(W[None, None, :, None], k, k[ref_idx]),
                           torch.where(W[None, None, :, None], v, v[ref_idx]), sw) for k, v, sw in cE]
                    aW = sample(padR, hw, noise)
                    aRef = aE[ref_idx]
                    # scores (text positions: those valid for both instructions; the empty third camera is out)
                    G = ST["G"]
                    m = torch.zeros(P, device="cuda")
                    m[:512] = 1.0
                    m[G["T"]] = (padE[0, G["T"]] & padE[1, G["T"]]).float()
                    hp = [gproj(hE[L], m) for L in range(N_LAYERS)]
                    vp = [gproj(cE[L][1][:, 0], m) for L in range(N_LAYERS)]
                    kp = [gproj(cE[L][0][:, 0], m) for L in range(N_LAYERS)]
                    R["h_proj"].append(torch.stack([x[0] for x in hp], 1).cpu().numpy())  # (NR, 18, 3)
                    R["h_cos"].append(torch.stack([x[1] for x in hp], 1).cpu().numpy())
                    R["h_dmg"].append(torch.stack([x[2] for x in hp], 1).cpu().numpy())
                    R["v_proj"].append(torch.stack([x[0] for x in vp], 1).cpu().numpy())
                    R["v_cos"].append(torch.stack([x[1] for x in vp], 1).cpu().numpy())
                    R["v_dmg"].append(torch.stack([x[2] for x in vp], 1).cpu().numpy())
                    R["k_proj"].append(torch.stack([x[0] for x in kp], 1).cpu().numpy())
                    R["k_cos"].append(torch.stack([x[1] for x in kp], 1).cpu().numpy())
                    R["act_full"].append(act_score(aE, aRef, dvecE).cpu().numpy())
                    R["act_wrist"].append(act_score(aW, aRef, dvecE).cpu().numpy())
                    e50 = aE - aRef
                    R["act_full50"].append(((e50 * dvecE).sum((1, 2)) / (dvecE ** 2).sum().clamp(min=1e-12))
                                           .cpu().numpy())
                    R["dmg_act"].append(((aE - aE[1:2])[:, :H_EXEC].flatten(1).norm(dim=1)
                                         / dvecE[:H_EXEC].norm().clamp(min=1e-12)).cpu().numpy())
                    R["base_wrist"].append(float(act_score(a_bw[None], aB[:1], dvec)[0]))
                    R["dist"].append(float(dvec[:H_EXEC].norm()))
                    dec = np.zeros((N_LAYERS, 2, 3), np.float32)  # (layer, query W/A, key group) share
                    mass = np.zeros((N_LAYERS, 2, 3), np.float32)
                    for L in range(N_LAYERS):
                        for qi, qg in enumerate(("W", "A")):
                            tot = sum(ST["dec"][L][(qg, kg)] for kg in GROUPS)
                            n2 = float((tot * tot).sum()) + 1e-12
                            for gi, kg in enumerate(GROUPS):
                                dec[L, qi, gi] = float((ST["dec"][L][(qg, kg)] * tot).sum()) / n2
                                mass[L, qi, gi] = ST["mass"][L][(qg, kg)]
                    R["dec"].append(dec)
                    R["mass"].append(mass)
                    R["rel_h"].append(np.array([[float((hB[L][1, G[g]] - hB[L][0, G[g]]).float().norm()
                                                       / hB[L][0, G[g]].float().norm()) for g in GROUPS]
                                                for L in range(N_LAYERS)], np.float32))
                    R["rel_v"].append(np.array([[float((cB[L][1][1, 0, G[g]] - cB[L][1][0, 0, G[g]]).float().norm()
                                                       / cB[L][1][0, 0, G[g]].float().norm()) for g in GROUPS]
                                                for L in range(N_LAYERS)], np.float32))
                    # checks: edit batch row 0 vs the base b run (numerics across batch sizes), relative to the
                    # instruction effect; frz W←T + W←A must leave the wrist as in row 1 (instruction a)
                    hl, hb = hE[N_LAYERS - 1], hB[N_LAYERS - 1]
                    vq = padB[1].bool()
                    R["check_h"].append(float((hl[0, vq] - hb[1, vq]).float().norm()
                                              / (hb[1, vq] - hb[0, vq]).float().norm()))
                    R["check_act"].append(float((aE[0] - aB[1]).norm() / dvec.norm().clamp(min=1e-12)))
                    iw = next(i for i, r in enumerate(rows) if r["cond"] == "frz_WT_WA")
                    R["frz_none_wrist"].append(float((hl[iw, 256:512] - hl[1, 256:512]).float().norm()
                                                     / (hl[0, 256:512] - hl[1, 256:512]).float().norm()))
            np.savez_compressed(fo, rows=json.dumps([{k: r[k] for k in ("cond", "kind", "instr")} for r in rows]),
                                meta=json.dumps(pr), frames=json.dumps(frames),
                                **{k: np.array(v) for k, v in R.items() if k != "check_eager"},
                                check_eager=np.array(R["check_eager"], np.float64))
            log(f"{pi + 1}/{len(pair_list)} {pr['id']} ({pr['cls']}): {len(frames)} frames, {time.time() - t0:.0f}s; "
                f"check h {max(R['check_h']):.2e} act {max(R['check_act']):.2e} frz_WT_WA wrist "
                f"{max(R['frz_none_wrist']):.2e}; base wrist-only {np.median(R['base_wrist']):.2f}"
                + (f"; eager check {R['check_eager']}" if R["check_eager"] else ""))
            checks.append(dict(pair=pr["id"], check_h=max(R["check_h"]), check_act=max(R["check_act"]),
                               frz_none_wrist=max(R["frz_none_wrist"])))
        (OUT / "checks.json").write_text(json.dumps(checks, indent=1))
        for h in handles:
            h.remove()


# ------------------------------------------------------------------ summary


def load_all() -> tuple[list[dict], list[dict]]:
    out = []
    for f in sorted((OUT / "pairs").glob("*.npz")):
        with np.load(f, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        d["rows"] = json.loads(str(d["rows"]))
        d["meta"] = json.loads(str(d["meta"]))
        out.append(d)
    return out, (out[0]["rows"] if out else [])


def summarize(args: argparse.Namespace) -> None:
    eps, rows = load_all()
    cls_of = {e["meta"]["id"]: e["meta"]["cls"] for e in eps}
    classes = sorted(set(cls_of.values()))
    gi = {g: i for i, g in enumerate(GROUPS)}
    b_rows = [i for i, r in enumerate(rows) if r["kind"] in ("cut", "frz", "none")]
    a_rows = {r["cond"]: i for i, r in enumerate(rows) if r["kind"] == "cut_a"}
    txt = []

    def pair_med(key: str, sel: Any) -> dict[str, np.ndarray]:
        """per class: median over pairs of the per-pair median over frames of e[key][..., sel]."""
        res = {}
        for c in classes:
            vals = [np.median(sel(e[key]), axis=0) for e in eps if e["meta"]["cls"] == c]
            res[c] = np.median(np.stack(vals), axis=0) if vals else None
        return res

    n = {c: sum(cls_of[e] == c for e in cls_of) for c in classes}
    txt.append(f"pairs: {n}; frames per pair {int(np.median([len(e['dist']) for e in eps]))}")
    chk = [(float(np.max(e["check_h"])), float(np.max(e["check_act"])), float(np.max(e["frz_none_wrist"])))
           for e in eps]
    txt.append(f"checks (max over pairs): edit-none vs base h {max(c[0] for c in chk):.2e} · act "
               f"{max(c[1] for c in chk):.2e} · frz W←T+W←A wrist change {max(c[2] for c in chk):.2e}")
    bw = pair_med("base_wrist", lambda x: x)
    dist = pair_med("dist", lambda x: x)
    txt.append("instruction effect ‖a_b − a_a‖ (10×7) / expert reads only b's wrist kv: "
               + " · ".join(f"{c} {dist[c]:.2f} / {bw[c]:.2f}" for c in classes))

    # 1. observational
    txt += ["", "## 1. no edits: where does the change of the wrist (W) / agentview (A) attention output come from",
            "share of ΔO by key group read (A / W / T), per layer; then attention mass of the queries on each group"]
    dec = pair_med("dec", lambda x: x)
    mass = pair_med("mass", lambda x: x)
    relh = pair_med("rel_h", lambda x: x)
    for c in classes:
        df = pd.DataFrame({f"W←{g}": dec[c][:, 0, gi[g]] for g in GROUPS} | {f"A←{g}": dec[c][:, 1, gi[g]]
                                                                             for g in GROUPS}
                          | {f"mass W←{g}": mass[c][:, 0, gi[g]] for g in GROUPS}
                          | {f"mass A←{g}": mass[c][:, 1, gi[g]] for g in GROUPS}
                          | {f"relΔh {g}": relh[c][:, gi[g]] for g in GROUPS})
        txt += [f"### {c}", df.round(3).to_string()]

    # 2. interventions: wrist values at layers 8–15 (what the expert reads), wrist residual, and the action
    txt += ["", "## 2. edits: share of the instruction-b effect that survives",
            "v_W8-15 = wrist cache values, layers 8–15 (proj, mean over layers) · h_W12 = wrist residual after layer 12 ·"
            " h_A6 = agentview residual after layer 6 · act_wrist = expert reads only the row's wrist kv ·"
            " act_full = whole cache · dmg = cut alone (a_cut vs a) relative to the instruction effect"]
    for c in classes:
        recs = []
        for i in b_rows:
            r = rows[i]
            sel_e = [e for e in eps if e["meta"]["cls"] == c]
            med = lambda k, f: float(np.median([np.median(f(e[k][:, i]), axis=0) for e in sel_e]))  # noqa: E731
            rec = dict(cond=r["cond"],
                       v_W8_15=med("v_proj", lambda x: x[:, 8:16, gi["W"]].mean(1)),
                       h_W12=med("h_proj", lambda x: x[:, 12, gi["W"]]),
                       h_W17=med("h_proj", lambda x: x[:, 17, gi["W"]]),
                       h_A6=med("h_proj", lambda x: x[:, 6, gi["A"]]),
                       v_A8_15=med("v_proj", lambda x: x[:, 8:16, gi["A"]].mean(1)),
                       act_wrist=med("act_wrist", lambda x: x), act_full=med("act_full", lambda x: x))
            if r["cond"] in a_rows:
                j = a_rows[r["cond"]]
                rec["dmg_vW"] = float(np.median([np.median(e["v_dmg"][:, j, 8:16, gi["W"]].mean(1)) for e in sel_e]))
                rec["dmg_act"] = float(np.median([np.median(e["dmg_act"][:, j]) for e in sel_e]))
            recs.append(rec)
        txt += [f"### {c}", pd.DataFrame(recs).set_index("cond").round(3).to_string()]

    # 3. layer profile of the wrist value share for the main freeze conditions
    txt += ["", "## 3. wrist cache values per layer (proj): frz W←A (direct only) vs frz W←T (via agentview only)"]
    for c in classes:
        sel_e = [e for e in eps if e["meta"]["cls"] == c]
        cols = {}
        for nm in ("frz_WA", "frz_WT", "frz_AT", "frz_WT_WA", "cut_WT", "cut_WA", "cut_AT"):
            i = next(k for k, r in enumerate(rows) if r["cond"] == nm and r["kind"] in ("frz", "cut"))
            cols[nm] = np.median(np.stack([np.median(e["v_proj"][:, i, :, gi["W"]], axis=0) for e in sel_e]), axis=0)
        txt += [f"### {c}", pd.DataFrame(cols).round(3).to_string()]
    (OUT / "summary.txt").write_text("\n".join(txt))
    print("\n".join(txt))


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--gpu", type=int, required=True)
    r.add_argument("--checkpoint", default="openpi:pi05_libero")
    r.add_argument("--limit-pairs", type=int, default=0)
    r.add_argument("--limit-frames", type=int, default=0)
    s = sp.add_parser("summarize")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else summarize(a)


if __name__ == "__main__":
    main()
