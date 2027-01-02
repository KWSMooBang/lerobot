"""T111b (phase 49, VLA-paper request): does a "decoupled" prefix pass still carry the instruction at the image rows?

KV^dec (VLA-paper spec v3, C1/C2) is a second prefix pass whose VLM mask blocks image <-> content text both ways
(image rows cannot read TC, TC rows cannot read image; TC = text tokens except <bos> and the final "\\n"; the two
sinks stay open both ways). Through the sinks the instruction could still reach the image rows across layers.

Closed-loop (π0.5 openpi pi05_libero, T105 protocol: held-out init 10-19, 10 episodes per pair, B rate):
  kv_img_dec   the action expert of A's run reads, at the image rows of every layer, the K/V of B's dec pass
  kv_img_vm    the same from kow_vg's one-direction V⁻ pass (rows img / cols instr blocked)
  self_dec / self_vm   the same passes of A's own prompt (the instruction-free reference: if the dec pass carried no
               instruction, B's and A's dec passes would give the same image K/V); leak = B(kv_img_dec) − B(self_dec)
  reference    kv_img (B's normal pass), base_A, base_B: the T105 runs (phase43_paper) on the same pairs and inits
Pairs: the 30 Goal train pairs T110 selected for MolmoAct2 and GR00T + the 10 LIBERO-Object follow pairs.

Offline (no episodes; A's self rollouts, selection inits 0-4, two pre-grasp calls each, as T109):
  attention mass between groups img · tc · bos · nl at VLM L0-17 in the normal, dec and V⁻ passes; value norms of the
  sinks relative to the image tokens; instruction content left at the image rows, ‖X(B) − X(A)‖ / ‖full(B) − full(A)‖
  for X = dec, V⁻ keys and values; open-loop action projection of the same transplants (T109's score).

Usage:
  python phase49_dec.py run --slots 1:3 [--conds kv_img_dec,self_dec,kv_img_vm,self_vm]
  python phase49_dec.py offline --gpu 1 [--limit-pairs 1 --limit-frames 1 --smoke]
  python phase49_dec.py summary
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
CIRCUIT = HERE.parent
SHORTCUT = CIRCUIT.parent
for p in (CIRCUIT, SHORTCUT, SHORTCUT / "sae", CIRCUIT / "phase43"):
    sys.path.insert(0, str(p))

ROOT = Path("/outputs/VLA-MI/circuit_tracing")
OUT = ROOT / "phase49_dec"
PHASE30 = Path("/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase30")
ALL_L = list(range(18))
DEC = [{"rows": "img", "cols": "tc"}, {"rows": "tc", "cols": "img"}]
VM = [{"rows": "img", "cols": "instr"}]
CONDS = {"kv_img_dec": ("B", DEC), "kv_img_vm": ("B", VM), "self_dec": ("A", DEC), "self_vm": ("A", VM)}
LEAK = (("kv_img_dec", "self_dec"), ("kv_img_vm", "self_vm"))
REF = ["base_A", "base_B", "kv_img"]
DRAWS, SEED = 10_000, 105


def _np(o: Any) -> Any:
    """json default for numpy scalars."""
    return o.item()


def pairs() -> list[dict]:
    """T110's 30 Goal train pairs (same for MolmoAct2 and GR00T) + the 10 LIBERO-Object follow pairs."""
    import pandas as pd

    from phase43_paper import libero_pairs

    mo = pd.read_csv(ROOT / "phase48_models" / "molmoact2" / "paper_episodes.csv")
    gr = pd.read_csv(ROOT / "phase48_models" / "groot" / "paper_episodes.csv")
    train = sorted(set(mo[mo.set == "train"].pair))
    assert train == sorted(set(gr[gr.set == "train"].pair)) and len(train) == 30
    allp = {p["id"]: p for p in libero_pairs("class:follow")}
    obj = sorted(i for i, p in allp.items() if p["set"] == "object")
    assert len(obj) == 10, obj
    return [allp[i] for i in train + obj]


def spec(cond: str, p: dict) -> dict:
    src, blk = CONDS[cond]
    return {"source_map": {p["instr_a"]: p["instr_b"] if src == "B" else p["instr_a"]}, "src_block": blk,
            "kv": [{"layers": ALL_L, "region": "img"}]}


def run(a: argparse.Namespace) -> None:
    import phase43_paper as p43

    p43.OUT = OUT  # job dirs: OUT/libero/<cond>/<pair>
    jobs = []
    for c in a.conds.split(","):
        for p in pairs():
            jobs.append(dict(pair=p, cond=c, spec=spec(c, p), jd=p43.job_dir(c, p["id"]), init_start=p43.INIT_START,
                             variant=f"t_{p['id']}"))
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    p43.run_jobs(jobs, a)
    summary(a)


# --------------------------------------------------------------------------------------------------------- summary
def _boot(k: np.ndarray, n: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    idx = rng.integers(0, len(k), (DRAWS, len(k)))
    b = (rng.binomial(n[idx], k[idx] / n[idx]) / n[idx]).mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def summary(a: argparse.Namespace) -> None:
    import pandas as pd

    from phase26_pairs import outcome

    P = {p["id"]: p for p in pairs()}
    rows = []
    for jf in sorted((OUT / "libero").glob("*/*/job.json")):
        job = json.loads(jf.read_text())
        ep = jf.parent / "episodes.jsonl"
        if not ep.exists():
            continue
        r = P[job["pair"]]
        for line in ep.read_text().splitlines():
            e = json.loads(line)
            rows.append(dict(pair=job["pair"], cond=job["cond"], set=r["set"], init=e["init_idx"], cls=outcome(e, r)))
    ref = pd.read_csv(ROOT / "phase43_paper" / "libero_episodes.csv")
    ref = ref[ref.pair.isin(P) & ref.cond.isin(REF) & ref.init.between(10, 19)][["pair", "cond", "set", "init", "cls"]]
    df = pd.concat([pd.DataFrame(rows), ref], ignore_index=True) if rows else ref
    df.to_csv(OUT / "episodes.csv", index=False)
    rng = np.random.default_rng(SEED)
    out = []
    for s, sel in (("train30", df.set == "train"), ("object10", df.set == "object")):
        for c in REF + list(CONDS):
            d = df[sel & (df.cond == c)]
            if d.empty:
                continue
            g = d.groupby("pair").cls
            k = g.agg(lambda x: int((x == "B").sum())).to_numpy()
            n = g.size().to_numpy()
            lo, hi = _boot(k, n, rng)
            frac = d.cls.value_counts(normalize=True)
            out.append(dict(set=s, cond=c, pairs=len(k), eps=int(n.sum()), B=float(np.mean(k / n)), B_lo=lo, B_hi=hi,
                            A=float(frac.get("A", 0)), other=float(frac.get("other", 0)), none=float(frac.get("none", 0))))
    t = pd.DataFrame(out)
    for s in t.set.unique():  # share of the kv_img effect over base_A (the same pairs)
        m = t.set == s
        b0 = t[m & (t.cond == "base_A")].B.iloc[0]
        b1 = t[m & (t.cond == "kv_img")].B.iloc[0]
        t.loc[m, "of_kv_img"] = (t[m].B - b0) / (b1 - b0)
    t.to_csv(OUT / "closed_loop.csv", index=False, float_format="%.3f")
    print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    lk = []  # PROTOCOL §3: leak = B(B source) − B(A source), paired by pair, two-level bootstrap
    for s, sv in (("train30", "train"), ("object10", "object")):
        for c1, c0 in LEAK:
            d1, d0 = (df[(df.set == sv) & (df.cond == c)].groupby("pair").cls for c in (c1, c0))
            k1, n1 = d1.agg(lambda x: int((x == "B").sum())), d1.size()
            k0, n0 = d0.agg(lambda x: int((x == "B").sum())), d0.size()
            ids = sorted(set(k1.index) & set(k0.index))
            if not ids:
                continue
            k1, n1, k0, n0 = (x.loc[ids].to_numpy() for x in (k1, n1, k0, n0))
            idx = rng.integers(0, len(ids), (DRAWS, len(ids)))
            b = (rng.binomial(n1[idx], k1[idx] / n1[idx]) / n1[idx] - rng.binomial(n0[idx], k0[idx] / n0[idx])
                 / n0[idx]).mean(1)
            lk.append(dict(set=s, leak=f"{c1} - {c0}", pairs=len(ids), diff=float(np.mean(k1 / n1 - k0 / n0)),
                           lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5))))
    if lk:
        pd.DataFrame(lk).to_csv(OUT / "closed_loop_leak.csv", index=False, float_format="%.3f")
        print(pd.DataFrame(lk).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


# --------------------------------------------------------------------------------------------------------- offline
GROUPS = ("img", "tc", "bos", "nl")
TRANSPLANTS = {"kv_img": 1, "kv_img_dec": 3, "kv_img_vm": 5, "self_dec": 2, "self_vm": 4}  # source batch row


def offline(a: argparse.Namespace) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    import torch
    from transformers import AttentionInterface
    from transformers.cache_utils import DynamicCache
    from transformers.models.gemma.modeling_gemma import eager_attention_forward

    from collect import noise_for
    from common import load_policy, load_tokenizer
    from lerobot.policies.common.flow_matching import euler_integrate
    from lerobot.policies.common.vla_utils import OPENPI_ATTENTION_MASK_VALUE, make_att_2d_masks
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    from patch_hooks import block_mask, block_regions
    from phase26_screen import frames_for

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    od = OUT / "offline"
    (od / "pairs").mkdir(parents=True, exist_ok=True)
    policy, pre, *_ = load_policy("pi05", "openpi:pi05_libero", "libero_goal", 5, "cuda")
    model = policy.model
    lm = model.paligemma_with_expert.paligemma.model.language_model
    tk = load_tokenizer()
    nshape = (model.config.chunk_size, model.config.max_action_dim)
    H_EXEC = 10
    rec: dict[str, Any] = {"G": None, "M": {}}

    def rec_attn(module: Any, query: Any, key: Any, value: Any, attention_mask: Any, scaling: float = 1.0,
                 dropout: float = 0.0, **kw: Any) -> tuple[Any, Any]:
        out, w = eager_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout,
                                         **kw)
        G = rec["G"]  # (n, 4, P) float group indicators
        if G is not None:
            wf = w.float().mean(1)  # (n, P, P) head mean
            cols = torch.einsum("nqk,ngk->nqg", wf, G)  # mass of each row on each column group
            rec["M"][module.layer_idx] = (torch.einsum("nqg,nrq->nrg", cols, G) / G.sum(-1, keepdim=True).clamp(min=1)
                                          ).cpu()  # (n, row group, col group): mean over the group's rows
        return out, w

    AttentionInterface.register("rec49", rec_attn)

    def prefix(ob: dict) -> tuple[Any, list, Any]:
        """Rows 0-5 = A, B normal · A, B dec · A, B V⁻ (one batch, one pass)."""
        images, img_masks = policy._preprocess_images(ob)
        states, state_masks = policy._prepare_memory_states(ob)
        tokens, masks = ob[OBS_LANGUAGE_TOKENS], ob[OBS_LANGUAGE_ATTENTION_MASK]
        embs, pad, att = model.embed_prefix(images, img_masks, tokens, masks, states, state_masks)
        assert not bool(att.any())
        m4 = model._prepare_attention_masks_4d(
            make_att_2d_masks(pad, att), dtype=embs.dtype if model.use_typed_attention_masks else None)
        regs = block_regions(tk, tokens, masks, pad)
        blk = torch.zeros_like(block_mask(regs, DEC))
        blk[2:4] = block_mask({k: v[2:4] for k, v in regs.items()}, DEC)
        blk[4:6] = block_mask({k: v[4:6] for k, v in regs.items()}, VM)
        neg = torch.as_tensor(OPENPI_ATTENTION_MASK_VALUE, dtype=m4.dtype, device=m4.device)
        m4 = torch.where(blk[:, None], neg, m4)
        off = pad.shape[1] - tokens.shape[1]
        bos = torch.zeros_like(regs["sink"])
        bos[:, off] = True
        G = torch.stack([regs["img"], regs["tc"], bos & regs["sink"], regs["sink"] & ~bos], 1).float()
        rec["G"], rec["M"] = G, {}
        lm.config._attn_implementation = "rec49"
        try:
            _, cache = model.paligemma_with_expert.forward(
                attention_mask=m4, position_ids=torch.cumsum(pad, 1) - 1, past_key_values=None,
                inputs_embeds=[embs, None], use_cache=True)
        finally:
            rec["G"] = None
            lm.config._attn_implementation = "eager"
        M = torch.stack([rec["M"][L] for L in ALL_L], 1)  # (6, 18, 4, 4)
        extra = dict(n_tc=regs["tc"].sum(1).tolist(), n_instr=regs["instr"].sum(1).tolist(), img=regs["img"])
        return pad, [(k, v) for k, v, *_ in cache], (M, G, extra)

    def sample(pad: Any, layers: list, noise: Any) -> Any:
        cache = DynamicCache(tuple((k, v, None) for k, v in layers))
        n = pad.shape[0]
        a_ = euler_integrate(lambda x, t: model.denoise_step(prefix_pad_masks=pad, past_key_values=cache, x_t=x,
                                                             timestep=t),
                             noise.expand(n, -1, -1), model.config.num_inference_steps,
                             precompute_times=model.precompute_denoise_times)
        return a_[:, :, :7].float()

    plist = pairs()
    if a.limit_pairs:
        plist = plist[: a.limit_pairs]
    wire_cache: dict[str, Any] = {}
    names = ["base_A", "base_B", *TRANSPLANTS]
    for pi, pr in enumerate(plist):
        fo = od / "pairs" / f"{pr['id']}.npz"
        if fo.exists() and not a.smoke:
            continue
        t0 = time.time()
        frames = [f for f in frames_for(PHASE30, pr["suite"], int(pr["a"]), 5, 2, 0) if f["phase"] == "pre"]
        if a.limit_frames:
            frames = frames[: a.limit_frames]
        R: dict[str, list] = {k: [] for k in ("M", "vnorm", "dv", "dk", "ed", "dd", "chk")}
        for fr in frames:
            if fr["wire"] not in wire_cache:
                with np.load(fr["wire"]) as z:
                    wire_cache[fr["wire"]] = {k: z[k] for k in ("image", "image2", "state")}
            d = wire_cache[fr["wire"]]
            c = fr["call"]
            img = torch.from_numpy(d["image"][c]).permute(2, 0, 1).float().div(255)
            img2 = torch.from_numpy(d["image2"][c]).permute(2, 0, 1).float().div(255)
            st = torch.from_numpy(d["state"][c]).float()
            sents = [pr["instr_a"], pr["instr_b"]] * 3
            ob = pre({"observation.images.image": img[None].repeat(6, 1, 1, 1),
                      "observation.images.image2": img2[None].repeat(6, 1, 1, 1),
                      "observation.state": st[None].repeat(6, 1), "task": sents})
            with torch.inference_mode():
                pad, layers, (M, G, ex) = prefix(ob)
                im = ex["img"][0]  # image positions (same in every row)
                assert bool((ex["img"] == im).all())
                # value / key norms per group: (6, 18, 4) mean over the group's positions
                vn = torch.stack([(v[:, 0].float().norm(dim=-1)[:, None, :] * G).sum(-1) / G.sum(-1).clamp(min=1)
                                  for _, v in layers], 1)
                # instruction content at the image rows: ‖X(B) − X(A)‖² per layer, X = normal · dec · V⁻
                dv = torch.stack([torch.stack([(v[2 * j + 1, 0, im].float() - v[2 * j, 0, im].float()).pow(2).sum()
                                               for j in range(3)]) for _, v in layers])  # (18, 3)
                dk = torch.stack([torch.stack([(k[2 * j + 1, 0, im].float() - k[2 * j, 0, im].float()).pow(2).sum()
                                               for j in range(3)]) for k, _ in layers])
                # open-loop: base_A = A's cache, base_B = B's whole cache (B's padding), then A's cache with the
                # image rows from another row (A's padding)
                tl = [[(k[:1], v[:1]) for k, v in layers], [(k[1:2], v[1:2]) for k, v in layers]]
                for src in TRANSPLANTS.values():
                    tl.append([(torch.where(im[None, None, :, None], k[src:src + 1], k[:1]),
                                torch.where(im[None, None, :, None], v[src:src + 1], v[:1])) for k, v in layers])
                lay = [(torch.cat([t[L][0] for t in tl]), torch.cat([t[L][1] for t in tl])) for L in ALL_L]
                pads = torch.cat([pad[:2], pad[:1].expand(len(tl) - 2, -1)])
                noise = noise_for(np.array([fr["ep_key"]]), np.array([c]), nshape, 0).cuda()
                act = sample(pads, lay, noise)[:, :H_EXEC].reshape(len(tl), -1)
                dd = act[1] - act[0]
                ed = ((act - act[0]) @ dd).cpu().numpy()  # ⟨e, d⟩ per transplant
                # checks: normal-pass rows vs a plain eager pass of the same prompts; blocked cells carry no mass
                chk = {}
                if fr is frames[0]:  # the same 6-row batch, no block, plain eager: rows 0-1 must match
                    images, img_masks = policy._preprocess_images(ob)
                    states, state_masks = policy._prepare_memory_states(ob)
                    e2, p2, a2 = model.embed_prefix(images, img_masks, ob[OBS_LANGUAGE_TOKENS],
                                                    ob[OBS_LANGUAGE_ATTENTION_MASK], states, state_masks)
                    m2 = model._prepare_attention_masks_4d(
                        make_att_2d_masks(p2, a2), dtype=e2.dtype if model.use_typed_attention_masks else None)
                    _, c2 = model.paligemma_with_expert.forward(
                        attention_mask=m2, position_ids=torch.cumsum(p2, 1) - 1, past_key_values=None,
                        inputs_embeds=[e2, None], use_cache=True)
                    rel = [[float((c2.layers[L].values[r].float() - layers[L][1][r].float()).norm()
                                  / c2.layers[L].values[r].float().norm()) for L in ALL_L] for r in range(6)]
                    chk["plain_vs_rec_rel_normal"] = max(max(rel[0]), max(rel[1]))  # ≈ 0
                    chk["plain_vs_rec_rel_edited"] = min(min(r_[1:]) for r_ in rel[2:])  # > 0 (dec / V⁻ rows)
                chk["dec_img_tc"] = float(M[2:4, :, 0, 1].max())
                chk["dec_tc_img"] = float(M[2:4, :, 1, 0].max())
                chk["vm_img_tc"] = float(M[4:6, :, 0, 1].max())
                chk["n_tc"], chk["n_instr"] = ex["n_tc"][:2], ex["n_instr"][:2]
            R["M"].append(M.numpy())
            R["vnorm"].append(vn.cpu().numpy())
            R["dv"].append(dv.cpu().numpy())
            R["dk"].append(dk.cpu().numpy())
            R["ed"].append(ed)
            R["dd"].append(float(dd @ dd))
            R["chk"].append(chk)
        proj = np.array(R["ed"]).sum(0) / np.sum(R["dd"])
        dvr = np.sqrt(np.array(R["dv"]).sum(0) / np.array(R["dv"]).sum(0)[:, :1])  # (18, 3) vs normal
        if a.smoke:
            log(f"{pr['id']}: {len(frames)} frames {time.time() - t0:.1f}s mem "
                f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB; checks {R['chk'][0]}")
            log("  open-loop proj " + ", ".join(f"{n} {x:+.3f}" for n, x in zip(names, proj)))
            log("  |dV img| dec/normal by layer " + " ".join(f"{x:.2f}" for x in dvr[:, 1]))
            log("  |dV img| V-/normal by layer " + " ".join(f"{x:.2f}" for x in dvr[:, 2]))
            Mm = np.array(R["M"]).mean(0)
            log("  dec tc->sinks " + " ".join(f"{x:.2f}" for x in (Mm[2:4, :, 1, 2] + Mm[2:4, :, 1, 3]).mean(0)))
            log("  dec img->sinks " + " ".join(f"{x:.2f}" for x in (Mm[2:4, :, 0, 2] + Mm[2:4, :, 0, 3]).mean(0)))
            return
        np.savez_compressed(fo, meta=json.dumps(pr, default=_np), frames=json.dumps(frames, default=_np), chk=json.dumps(R["chk"], default=_np),
                            names=json.dumps(names), M=np.array(R["M"]), vnorm=np.array(R["vnorm"]),
                            dv=np.array(R["dv"]), dk=np.array(R["dk"]), ed=np.array(R["ed"]), dd=np.array(R["dd"]))
        log(f"{pi + 1}/{len(plist)} {pr['id']} ({pr['set']}): {len(frames)} frames {time.time() - t0:.0f}s; "
            f"proj " + " ".join(f"{n} {x:+.2f}" for n, x in zip(names, proj)))
    offline_summary(a)


def offline_summary(a: argparse.Namespace) -> None:
    import pandas as pd

    od = OUT / "offline"
    fs = sorted((od / "pairs").glob("*.npz"))
    rng = np.random.default_rng(SEED)
    per: dict[str, dict] = {}
    for f in fs:
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        names = json.loads(str(z["names"]))
        per[meta["id"]] = dict(set=meta["set"], names=names, M=z["M"].mean(0), vn=z["vnorm"].mean(0),
                               dv=z["dv"].sum(0), dk=z["dk"].sum(0), proj=z["ed"].sum(0) / z["dd"].sum(),
                               chk=json.loads(str(z["chk"])))
    if not per:
        print("no offline pairs yet")
        return
    names = next(iter(per.values()))["names"]
    rows, lay = [], []
    for s, sel in (("train30", "train"), ("object10", "object")):
        ids = [i for i, p in per.items() if p["set"] == sel]
        if not ids:
            continue
        P = np.array([per[i]["proj"] for i in ids])  # (pairs, names)
        idx = rng.integers(0, len(ids), (DRAWS, len(ids)))
        for j, n in enumerate(names):
            b = P[idx, j].mean(1)
            rows.append(dict(set=s, transplant=n, pairs=len(ids), proj=float(P[:, j].mean()),
                             lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5))))
        for c1, c0 in LEAK:  # PROTOCOL §3 analogue, open-loop: paired difference and its share of kv_img
            dlt = P[:, names.index(c1)] - P[:, names.index(c0)]
            kv = P[:, names.index("kv_img")]
            bd, sh = dlt[idx].mean(1), dlt[idx].mean(1) / kv[idx].mean(1)
            rows.append(dict(set=s, transplant=f"{c1} - {c0}", pairs=len(ids), proj=float(dlt.mean()),
                             lo=float(np.percentile(bd, 2.5)), hi=float(np.percentile(bd, 97.5)),
                             share_of_kv_img=float(dlt.mean() / kv.mean()), share_lo=float(np.percentile(sh, 2.5)),
                             share_hi=float(np.percentile(sh, 97.5))))
        # instruction content at the image rows: pooled over pairs (sums of squares), per layer and all layers
        dv = np.array([per[i]["dv"] for i in ids]).sum(0)  # (18, 3)
        dk = np.array([per[i]["dk"] for i in ids]).sum(0)
        M = np.array([per[i]["M"] for i in ids]).mean(0)  # (6, 18, 4, 4)
        vn = np.array([per[i]["vn"] for i in ids]).mean(0)  # (6, 18, 4)
        for L in ALL_L:
            r = dict(set=s, layer=L)
            for j, x in ((1, "dec"), (2, "vm")):  # layer 0: image K/V do not depend on the text (0 / 0)
                r[f"dV_{x}/normal"] = float(np.sqrt(dv[L, j] / dv[L, 0])) if dv[L, 0] > 0 else None
                r[f"dK_{x}/normal"] = float(np.sqrt(dk[L, j] / dk[L, 0])) if dk[L, 0] > 0 else None
            for pj, x in ((0, "normal"), (1, "dec"), (2, "vm")):
                m = M[2 * pj: 2 * pj + 2, L].mean(0)  # (row group, col group), A and B rows averaged
                r[f"{x}:tc->sinks"] = float(m[1, 2] + m[1, 3])
                r[f"{x}:sinks->tc"] = float((m[2, 1] + m[3, 1]) / 2)
                r[f"{x}:img->sinks"] = float(m[0, 2] + m[0, 3])
                r[f"{x}:img->tc"] = float(m[0, 1])
                r[f"{x}:tc->img"] = float(m[1, 0])
                r[f"{x}:img->bos"], r[f"{x}:img->nl"] = float(m[0, 2]), float(m[0, 3])
                r[f"{x}:tc->bos"], r[f"{x}:tc->nl"] = float(m[1, 2]), float(m[1, 3])
                r[f"{x}:bos->tc"], r[f"{x}:nl->tc"] = float(m[2, 1]), float(m[3, 1])
            for pj, x in ((0, "normal"), (1, "dec")):
                v = vn[2 * pj: 2 * pj + 2, L].mean(0)  # img · tc · bos · nl
                r[f"{x}:|v_bos|/|v_img|"] = float(v[2] / v[0])
                r[f"{x}:|v_nl|/|v_img|"] = float(v[3] / v[0])
            lay.append(r)
        tot = dict(set=s, layer="all")
        for j, x in ((1, "dec"), (2, "vm")):
            tot[f"dV_{x}/normal"] = float(np.sqrt(dv[:, j].sum() / dv[:, 0].sum()))
            tot[f"dK_{x}/normal"] = float(np.sqrt(dk[:, j].sum() / dk[:, 0].sum()))
        lay.append(tot)
    pd.DataFrame(rows).to_csv(od / "open_loop_proj.csv", index=False, float_format="%.3f")
    pd.DataFrame(lay).to_csv(od / "layers.csv", index=False, float_format="%.4f")
    chk = [c for p in per.values() for c in p["chk"]]
    checks = dict(pairs=len(per), frames=len(chk),
                  plain_vs_rec_rel_normal=max(c.get("plain_vs_rec_rel_normal", 0.0) for c in chk),
                  plain_vs_rec_rel_edited_min=min(c.get("plain_vs_rec_rel_edited", 1.0) for c in chk),
                  dec_img_tc_max=max(c["dec_img_tc"] for c in chk), dec_tc_img_max=max(c["dec_tc_img"] for c in chk),
                  vm_img_tc_max=max(c["vm_img_tc"] for c in chk),
                  tc_minus_instr=sorted({a_ - b_ for c in chk for a_, b_ in zip(c["n_tc"], c["n_instr"])}))
    (od / "checks.json").write_text(json.dumps(checks, indent=1))
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(json.dumps(checks))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "summary", "offline", "offline-summary"])
    ap.add_argument("--slots", default="1:3")
    ap.add_argument("--conds", default="kv_img_dec,self_dec,kv_img_vm,self_vm")
    ap.add_argument("--video", default="first:1")
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--limit-pairs", type=int, default=0)
    ap.add_argument("--limit-frames", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"run": run, "summary": summary, "offline": offline, "offline-summary": offline_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
