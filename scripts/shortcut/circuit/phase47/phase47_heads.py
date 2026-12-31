"""T109 (phase 47): which attention heads carry π0.5's instruction route? Per-head activation patching, open-loop.

T105 (phase43) located the route at the level of regions and layers: the action expert reads the instruction from the
image tokens' keys / values (kv_img ≈ base_B, the text K/V alone ≈ 0), and the image tokens take it from the text
inside the VLM at layers 4–9 (frzT / openT edge freezes, residual windows, held-out ℓs 4). Here both sites are split
into the 8 query heads of each layer. Gemma uses multi-query attention (8 query heads share one K/V head), so a "head"
is a query head: its attention pattern and its output before o_proj.

Pairs and checkpoint: the phase43 follow pairs, openpi pi05_libero (Goal train 88 · compose 3 · Object 10 · Long 5).
Frames: A's own rollouts on the selection init states 0–4 (phase30 self baselines; Long: new self runs in
frames_long/), the two pre-grasp policy calls per init that T104 uses — none of the paper's init states (10–29).

Per frame, one noise for every row (sae.collect.noise_for(ep_key, call)):
  a_A  instruction A, no patch      a_B  instruction B, no patch      a_I  kv_img (A's text K/V, B's image K/V)
Rows
  Site V (VLM: image queries ← text keys, in the source pass with instruction B; A's unedited run sits in the same
  batch and supplies the frozen keys / values, as patch_hooks' T105 "edges"):
    nV:L{l}h{h}   head h of layer l: image queries read A's text keys / values (per-head frzT_img)
    sV:L{l}h{h}   every head of every layer frozen so, except head h of layer l (per-head openT_img)
    nV:L{l} / sV:L{l}   all 8 heads of layer l;  nV:W{a}-{b} / sV:W{a}-{b}  = phase43 frzT_img / openT_img windows
    V:none (nothing frozen: = a_I up to batch numerics), V:all (everything frozen: = a_A, check)
    The action expert reads the image K/V of that pass and A's text K/V (phase43's frzT / openT readout).
  Site E (action expert: its query heads read the prefix K/V at every layer and denoising step):
    sE:L{l}h{h}   expert reads A's prefix, except head h of layer l, which reads kv_img (B's image K/V)
    nE:L{l}h{h}   expert reads kv_img, except head h of layer l, which reads A's prefix
    sE:L{l} / nE:L{l}; sE:W{a}-{b} = phase43 kv_img_L windows, nE:W{a}-{b} = nec_img_L windows; E:none (= a_A),
    E:all (= a_I, check)
  Attention edits follow patch_hooks.edge_attn: the eager output is computed as usual and only the edited
  (row, query position, head) entries are replaced by an eager pass over the modified keys / values / mask, so rows
  without edits are bit-identical to eager.
Score (T100 / T104): proj = ⟨a_X − a_A, a_B − a_A⟩ / ‖a_B − a_A‖² on the executed chunk (LIBERO 10 × 7, normalised
actions); also on the 50-step chunk. Executed-chunk actions of every row are saved (float16) so that other
references (e.g. a_I) can be used later.
Per-pair score (decided before the run): frames pooled as Σ_f ⟨e_f, d_f⟩ / Σ_f ‖d_f‖² (frames where the instruction
barely changes the action weigh little); mean over pairs, pair bootstrap (10,000, seed 109) per set.
Site V also records a mediator: per layer, the projection of the image values' change (row − A) on (B − A).

Usage (sc-layout venv, PYTHONPATH=<repo>/src):
  python phase47_heads.py libero --gpu 6 [--limit-pairs 1 --limit-frames 1 --smoke]
  python phase47_heads.py libero-summary
  python phase47_heads.py libero --gpu 6 --stage topk      # stage 2: top-k heads on selection inits 5–9
  python phase47_heads.py libero-topk-summary
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
CIRC = HERE.parent
SHORTCUT = CIRC.parent
for _p in (str(HERE), str(CIRC), str(SHORTCUT), str(SHORTCUT / "sae"), str(CIRC / "phase43")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import numpy as np  # noqa: E402

OUT = Path("/outputs/VLA-MI/circuit_tracing/phase47_heads")
PHASE30 = Path("/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase30")
N_LAYERS, N_HEADS, N_IMG = 18, 8, 256
V_WIN = [(0, 3), (4, 7), (8, 11), (12, 17)]  # phase43 frzT_img / openT_img windows
E_SUF_WIN = [(0, 3), (4, 7), (8, 11), (12, 15), (16, 17)]  # phase43 kv_img_L windows
E_NEC_WIN = [(8, 17), (8, 15), (12, 15)]  # phase43 nec_img_L windows
SEED = 109


# ------------------------------------------------------------------ rows


def make_rows(v_layers: list[int], e_layers: list[int]) -> list[dict]:
    """Row specs. Site V: frz (18, 8) bool = heads whose image queries read A's text. Site E: base cache ("A" or
    "I") and alt (18, 8) bool = heads that read the other cache."""
    rows: list[dict] = []
    zero = np.zeros((N_LAYERS, N_HEADS), bool)

    def one(ls: Any, h: int | None = None) -> np.ndarray:
        m = zero.copy()
        if h is None:
            m[ls] = True
        else:
            m[ls, h] = True
        return m

    for L in v_layers:
        for h in range(N_HEADS):
            rows.append(dict(name=f"nV:L{L}h{h}", site="V", frz=one(L, h)))
            rows.append(dict(name=f"sV:L{L}h{h}", site="V", frz=~one(L, h)))
    for L in range(N_LAYERS):
        rows.append(dict(name=f"nV:L{L}", site="V", frz=one(L)))
        rows.append(dict(name=f"sV:L{L}", site="V", frz=~one(L)))
    for a, b in V_WIN:
        rows.append(dict(name=f"nV:W{a}-{b}", site="V", frz=one(slice(a, b + 1))))
        rows.append(dict(name=f"sV:W{a}-{b}", site="V", frz=~one(slice(a, b + 1))))
    rows.append(dict(name="V:none", site="V", frz=zero.copy()))
    rows.append(dict(name="V:all", site="V", frz=~zero))
    for L in e_layers:
        for h in range(N_HEADS):
            rows.append(dict(name=f"sE:L{L}h{h}", site="E", base="A", alt=one(L, h)))
            rows.append(dict(name=f"nE:L{L}h{h}", site="E", base="I", alt=one(L, h)))
    for L in range(N_LAYERS):
        rows.append(dict(name=f"sE:L{L}", site="E", base="A", alt=one(L)))
        rows.append(dict(name=f"nE:L{L}", site="E", base="I", alt=one(L)))
    for a, b in E_SUF_WIN:
        rows.append(dict(name=f"sE:W{a}-{b}", site="E", base="A", alt=one(slice(a, b + 1))))
    for a, b in E_NEC_WIN:
        rows.append(dict(name=f"nE:W{a}-{b}", site="E", base="I", alt=one(slice(a, b + 1))))
    rows.append(dict(name="E:none", site="E", base="A", alt=zero.copy()))
    rows.append(dict(name="E:all", site="E", base="A", alt=~zero))
    return rows


def parse_layers(s: str) -> list[int]:
    out: list[int] = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


# ------------------------------------------------------------------ the patched model


class HeadPatcher:
    """Per-head edits of a PI05Pytorch: site V (VLM prefix pass, image ← text edges frozen to row 0 of the batch) and
    site E (action expert heads reading an alternative prefix cache). Benchmark independent: callers give the
    preprocessed observation batch (policy preprocessor output)."""

    def __init__(self, policy: Any) -> None:
        import torch
        from transformers import AttentionInterface
        from transformers.models.gemma import modeling_gemma as mg

        from lerobot.policies.common.vla_utils import OPENPI_ATTENTION_MASK_VALUE

        self.torch = torch
        self.policy = policy
        self.model = policy.model
        self.lm = self.model.paligemma_with_expert.paligemma.model.language_model
        self.expert_ids = {id(layer.self_attn) for layer in self.model.paligemma_with_expert.gemma_expert.model.layers}
        self.NEG = OPENPI_ATTENTION_MASK_VALUE
        self.V: dict[str, Any] | None = None
        self.E: dict[str, Any] | None = None
        orig = mg.eager_attention_forward
        self.orig = orig
        pat = self

        def v_attn(module: Any, query: Any, key: Any, value: Any, attention_mask: Any, scaling: float = 1.0,
                   dropout: float = 0.0, **kw: Any) -> tuple[Any, Any]:
            out, w = orig(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)
            V = pat.V
            if V is None:
                return out, w
            F = V["F"][:, module.layer_idx]  # (n, H) bool; row 0 (instruction A) never frozen
            rows = F.any(1).nonzero()[:, 0]
            if rows.numel() == 0:
                return out, w
            T = V["T"]  # (P,) text-block columns
            k_mod = torch.where(T[None, None, :, None], key[:1], key[rows])
            v_mod = torch.where(T[None, None, :, None], value[:1], value[rows])
            m_y = torch.where(V["valid"][rows][:, None, :, None] & V["valid"][0][None, None, None, :], 0.0,
                              pat.NEG).to(attention_mask.dtype)
            mask_mod = torch.where(T[None, None, None, :], m_y, attention_mask[rows])
            o2, _ = orig(module, query[rows], k_mod, v_mod, mask_mod, scaling=scaling, dropout=dropout, **kw)
            sel = V["Xq"][rows][:, :, None, None] & F[rows][:, None, :, None]  # out: (n, P, H, d)
            out = out.clone()
            out[rows] = torch.where(sel, o2, out[rows])
            return out, w

        def e_attn(module: Any, query: Any, key: Any, value: Any, attention_mask: Any, scaling: float = 1.0,
                   dropout: float = 0.0, **kw: Any) -> tuple[Any, Any]:
            out, w = orig(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)
            E = pat.E
            if E is None or id(module) not in pat.expert_ids:
                return out, w
            L = module.layer_idx
            M = E["M"][:, L]  # (n, H)
            rows = M.any(1).nonzero()[:, 0]
            if rows.numel() == 0:
                return out, w
            Pp = key.shape[2] - query.shape[2]  # prefix length (key = [cached prefix; suffix])
            ka = torch.cat([E["altK"][L][rows], key[rows, :, Pp:]], 2)
            va = torch.cat([E["altV"][L][rows], value[rows, :, Pp:]], 2)
            o2, _ = orig(module, query[rows], ka, va, attention_mask[rows], scaling=scaling, dropout=dropout, **kw)
            out = out.clone()
            out[rows] = torch.where(M[rows][:, None, :, None], o2, out[rows])
            return out, w

        AttentionInterface.register("headV", v_attn)
        mg.eager_attention_forward = e_attn  # GemmaAttention looks the eager function up at call time

    # -- prefix
    def prefix(self, ob: dict, frz: Any = None) -> tuple[Any, list, int]:
        """Prefix pass of a preprocessed batch. frz (n, 18, 8) bool (row 0 must be unedited) or None. Returns the pad
        mask, [(keys, values)] per layer and the first text position."""
        torch = self.torch
        from lerobot.policies.common.vla_utils import make_att_2d_masks
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

        policy, model = self.policy, self.model
        images, img_masks = policy._preprocess_images(ob)
        states, state_masks = policy._prepare_memory_states(ob)
        tokens, masks = ob[OBS_LANGUAGE_TOKENS], ob[OBS_LANGUAGE_ATTENTION_MASK]
        embs, pad, att = model.embed_prefix(images, img_masks, tokens, masks, states, state_masks)
        assert not bool(att.any()), "prefix is not fully bidirectional"
        P = pad.shape[1]
        off = P - tokens.shape[1]
        m4 = model._prepare_attention_masks_4d(
            make_att_2d_masks(pad, att), dtype=embs.dtype if model.use_typed_attention_masks else None)
        if frz is not None:
            idx = torch.arange(P, device=pad.device)
            valid = pad.bool()
            assert not bool(frz[0].any()), "row 0 is the unedited instruction-A run"
            self.V = {"F": frz, "T": idx >= off, "valid": valid, "Xq": valid & (idx < off)[None]}
        self.lm.config._attn_implementation = "headV"  # = the model's eager attention where nothing is edited
        try:
            _, cache = model.paligemma_with_expert.forward(
                attention_mask=m4, position_ids=torch.cumsum(pad, 1) - 1, past_key_values=None,
                inputs_embeds=[embs, None], use_cache=True)
        finally:
            self.V = None
            self.lm.config._attn_implementation = "eager"
        return pad, [(k, v) for k, v, *_ in cache], off

    # -- sampling
    def sample(self, pad: Any, layers: list, noise: Any, alt: list | None = None, M: Any = None,
               chunk: int = 64) -> Any:
        """Actions (n, 50, 7) from per-row caches; alt [(keys, values)] per layer + M (n, 18, 8): expert heads that
        read alt instead."""
        torch = self.torch
        from transformers.cache_utils import DynamicCache

        from lerobot.policies.common.flow_matching import euler_integrate

        model = self.model
        outs = []
        for i in range(0, pad.shape[0], chunk):
            sl = slice(i, i + chunk)
            cache = DynamicCache(tuple((k[sl], v[sl], None) for k, v in layers))
            n = pad[sl].shape[0]
            if alt is not None and bool(M[sl].any()):
                self.E = {"M": M[sl], "altK": [k[sl] for k, _ in alt], "altV": [v[sl] for _, v in alt]}
            try:
                a_ = euler_integrate(lambda x, t, c=cache, s=sl: model.denoise_step(
                    prefix_pad_masks=pad[s], past_key_values=c, x_t=x, timestep=t),
                    noise.expand(n, -1, -1), model.config.num_inference_steps,
                    precompute_times=model.precompute_denoise_times)
            finally:
                self.E = None
            outs.append(a_[:, :, :7].float())
        return torch.cat(outs)


def proj(x: Any, ref: Any, d: Any, h: int | None) -> Any:
    """⟨x − ref, d⟩ / ‖d‖² per row over the first h steps (all if None); x (n, T, 7), ref / d (T, 7)."""
    sl = slice(0, h)
    e = (x - ref[None])[:, sl]
    return (e * d[None, sl]).sum((1, 2)) / (d[sl] ** 2).sum().clamp(min=1e-12)


def screen_frame(hp: HeadPatcher, rows: list[dict], make_batch: Any, sents: tuple[str, str], noise: Any,
                 h_exec: int, v_chunk: int = 24, e_chunk: int = 64, extra_checks: bool = False) -> dict:
    """All rows on one frame. make_batch(list of instructions) -> preprocessed batch of that frame."""
    torch = hp.torch
    a_txt, b_txt = sents
    with torch.inference_mode():
        padAB, cAB, off = hp.prefix(make_batch([a_txt, b_txt]))
        P = padAB.shape[1]
        img = torch.zeros(P, dtype=torch.bool, device=padAB.device)
        img[:off] = True
        im4 = img[None, None, :, None]
        cA = [(k[:1], v[:1]) for k, v in cAB]
        cB = [(k[1:2], v[1:2]) for k, v in cAB]
        cI = [(torch.where(im4, kb, ka), torch.where(im4, vb, va)) for (ka, va), (kb, vb) in zip(cA, cB, strict=True)]
        pad3 = torch.cat([padAB[:1], padAB[1:2], padAB[:1]])
        base = hp.sample(pad3, [tuple(torch.cat(x) for x in zip(*kv, strict=True)) for kv in
                                zip(cA, cB, cI, strict=True)], noise)
        aA, aB, aI = base[0], base[1], base[2]
        d = aB - aA
        NR = len(rows)
        acts = torch.zeros(NR, aA.shape[0], 7, device=aA.device)
        vrows = [i for i, r in enumerate(rows) if r["site"] == "V"]
        erows = [i for i, r in enumerate(rows) if r["site"] == "E"]
        # image-value mediator reference: (B − A) of the image values per layer (valid image positions)
        vimg = padAB[0].bool() & img
        dV = [(v[1, 0, vimg] - v[0, 0, vimg]).float() for _, v in cAB]
        vmed = np.zeros((len(vrows), N_LAYERS), np.float32)
        chk: dict[str, float] = {}
        for c0 in range(0, len(vrows), v_chunk):
            ids = vrows[c0:c0 + v_chunk]
            n = len(ids)
            frz = torch.zeros(n + 1, N_LAYERS, N_HEADS, dtype=torch.bool, device=aA.device)
            frz[1:] = torch.from_numpy(np.stack([rows[i]["frz"] for i in ids])).to(aA.device)
            pad, cache, _ = hp.prefix(make_batch([a_txt] + [b_txt] * n), frz)
            rd = [(torch.where(im4, k[1:], k[:1].expand(n, -1, -1, -1)),
                   torch.where(im4, v[1:], v[:1].expand(n, -1, -1, -1))) for k, v in cache]
            acts[ids] = hp.sample(pad[:1].expand(n, -1), rd, noise)
            for L, (_, v) in enumerate(cache):
                e = (v[1:, 0][:, vimg] - v[:1, 0][:, vimg]).float()
                vmed[c0:c0 + n, L] = ((e * dV[L][None]).sum((1, 2)) / (dV[L] ** 2).sum().clamp(min=1e-12)).cpu().numpy()
            if extra_checks:
                for j, i in enumerate(ids):
                    if rows[i]["name"] == "V:all":  # every edge frozen: the image K/V equal A's row
                        chk["Vall_kv_maxabs"] = max(float((cache[L][0][1 + j, :, vimg] - cache[L][0][0, :, vimg])
                                                          .abs().max()) for L in range(N_LAYERS))
                    if rows[i]["name"] == "V:none":  # nothing frozen: B's image values as in the base pass,
                        # relative to the instruction effect (B − A) of each layer (batch numerics only)
                        chk["Vnone_v_rel"] = max(float((cache[L][1][1 + j, 0, vimg] - cB[L][1][0, 0, vimg])
                                                       .float().norm() / dV[L].norm().clamp(min=1e-12))
                                                 for L in range(N_LAYERS))
        for c0 in range(0, len(erows), e_chunk):
            ids = erows[c0:c0 + e_chunk]
            n = len(ids)
            isI = torch.tensor([rows[i]["base"] == "I" for i in ids], device=aA.device)[:, None, None, None]
            main = [(torch.where(isI, kI, kA).expand(n, -1, -1, -1).contiguous(),
                     torch.where(isI, vI, vA).expand(n, -1, -1, -1).contiguous())
                    for (kA, vA), (kI, vI) in zip(cA, cI, strict=True)]
            alt = [(torch.where(isI, kA, kI).expand(n, -1, -1, -1).contiguous(),
                    torch.where(isI, vA, vI).expand(n, -1, -1, -1).contiguous())
                   for (kA, vA), (kI, vI) in zip(cA, cI, strict=True)]
            M = torch.from_numpy(np.stack([rows[i]["alt"] for i in ids])).to(aA.device)
            acts[ids] = hp.sample(padAB[:1].expand(n, -1), main, noise, alt=alt, M=M, chunk=e_chunk)
        pe = proj(acts, aA, d, h_exec)
        p50 = proj(acts, aA, d, None)
        nm = {r["name"]: i for i, r in enumerate(rows)}
        dn = d[:h_exec].norm().clamp(min=1e-12)
        for k, ref in (("V:none", aI), ("V:all", aA), ("E:none", aA), ("E:all", aI)):
            chk[k] = float((acts[nm[k], :h_exec] - ref[:h_exec]).norm() / dn)
        return dict(proj=pe.cpu().numpy(), proj50=p50.cpu().numpy(),
                    act=acts[:, :h_exec].cpu().numpy().astype(np.float16),
                    base=torch.stack([aA, aB, aI]).cpu().numpy(), vmed=vmed,
                    dist=float(d[:h_exec].norm()), proj_I=float(proj(aI[None], aA, d, h_exec)[0]), chk=chk)


# ------------------------------------------------------------------ LIBERO


def long_frames(a: int, inits: int, n_pre: int, root: Path | None = None, init_lo: int = 0) -> list[dict]:
    """Pre-grasp calls of the Long self runs (frames_long/self: inits 0–4; frames_long/self_i5_9: 5–9; condition C0 =
    the task's own instruction), inits init_lo … inits − 1."""
    root = root or OUT / "frames_long" / "self"
    eps = {(e["task_id"], e["init_idx"]): e for e in map(json.loads, (root / "episodes.jsonl").read_text().splitlines())}
    out = []
    for i in range(init_lo, inits):
        if (a, i) not in eps:
            continue
        wire_p = next((root / "wire" / "libero_10" / f"task{a:02d}").glob(f"*init{i:02d}.npz"))
        steps_p = root / "steps" / "libero_10" / f"task{a:02d}" / wire_p.name
        wire = np.load(wire_p)
        held = [bool(x) for x in np.load(steps_p)["grasped"]]
        calls = [(c, t, held[t - 1] if t > 0 else False) for c, t in enumerate(wire["t"].tolist()) if t < len(held)]
        first = next((k for k, x in enumerate(calls) if x[2]), len(calls))
        pre = calls[:first]
        if len(pre) > n_pre:
            pre = [pre[int(round(j * (len(pre) - 1) / max(n_pre - 1, 1)))] for j in range(n_pre)]
        for c, t, h in pre:
            out.append(dict(suite="libero_10", a=a, init=i, call=c, t=t, held=h, phase="pre", wire=str(wire_p),
                            ep_key=89000 + 10 * a + i))
    return out


def libero_pairs() -> list[dict]:
    from phase43_paper import LONG_ROOT
    from phase43_paper import libero_pairs as p43

    out = []
    for p in p43("class:follow") + p43("class:follow", LONG_ROOT):
        out.append(dict(id=p["id"], suite=p["suite"], set=p["set"], a=int(p["a"]), instr_a=p["instr_a"],
                        instr_b=p["instr_b"]))
    return out


TOPK = (1, 2, 4, 8)


def topk_rows(scores_csv: Path) -> tuple[list[dict], dict]:
    """Stage 2 (PROTOCOL: decided before the screen; reference and ranking set decided by the person 12-31 11:00):
    the top-k single heads of sV / sE by the Goal-train pair score of the screen, patched together, and the layer-level
    reference = every head of the layers those k heads sit in. Also the necessity counterparts (nV / nE) and the
    screen's reference rows."""
    import pandas as pd

    df = pd.read_csv(scores_csv)
    d = df[(df.set == "train") & df["head"].notna()]
    rank = {}
    for k_ in ("sV", "sE"):
        h = d[d.kind == k_].sort_values("mean", ascending=False).head(max(TOPK))
        rank[k_] = [(int(r["layer"]), int(r["head"]), float(r["mean"])) for _, r in h.iterrows()]
    zero = np.zeros((N_LAYERS, N_HEADS), bool)

    def heads(hs: list) -> np.ndarray:
        m = zero.copy()
        for L, h, _ in hs:
            m[L, h] = True
        return m

    def layers(hs: list) -> np.ndarray:
        m = zero.copy()
        m[sorted({L for L, _, _ in hs})] = True
        return m

    rows: list[dict] = []
    for k in TOPK:
        hv, he = rank["sV"][:k], rank["sE"][:k]
        rows += [dict(name=f"sV:top{k}", site="V", frz=~heads(hv)), dict(name=f"sV:lay{k}", site="V", frz=~layers(hv)),
                 dict(name=f"nV:top{k}", site="V", frz=heads(hv)), dict(name=f"nV:lay{k}", site="V", frz=layers(hv)),
                 dict(name=f"sE:top{k}", site="E", base="A", alt=heads(he)),
                 dict(name=f"sE:lay{k}", site="E", base="A", alt=layers(he)),
                 dict(name=f"nE:top{k}", site="E", base="I", alt=heads(he)),
                 dict(name=f"nE:lay{k}", site="E", base="I", alt=layers(he))]
    w47 = zero.copy()
    w47[4:8] = True
    l14 = zero.copy()
    l14[14] = True
    rows += [dict(name="sV:W4-7", site="V", frz=~w47), dict(name="nV:W4-7", site="V", frz=w47),
             dict(name="V:none", site="V", frz=zero.copy()), dict(name="V:all", site="V", frz=~zero),
             dict(name="sE:L14", site="E", base="A", alt=l14), dict(name="nE:L14", site="E", base="I", alt=l14),
             dict(name="E:none", site="E", base="A", alt=zero.copy()), dict(name="E:all", site="E", base="A", alt=~zero)]
    return rows, rank


def libero(args: argparse.Namespace) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch

    from collect import noise_for
    from common import load_policy
    from phase26_screen import frames_for

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    topk = args.stage == "topk"
    od = OUT / ("libero_topk" if topk else "libero")
    (od / "pairs").mkdir(parents=True, exist_ok=True)
    if topk:  # stage 2: other frames (selection inits 5–9), heads ranked on the screen's Goal-train scores
        rows, rank = topk_rows(OUT / "libero" / "summary" / "scores.csv")
        (od / "topk_rank.json").write_text(json.dumps(rank, indent=1))
    else:
        rows = make_rows(parse_layers(args.v_layers), parse_layers(args.e_layers))
    (od / "rows.json").write_text(json.dumps([r["name"] for r in rows]))
    pairs = libero_pairs()
    if args.pairs:
        keep = set(args.pairs.split(","))
        pairs = [p for p in pairs if p["id"] in keep]
    if args.limit_pairs:
        pairs = pairs[: args.limit_pairs]
    policy, pre, *_ = load_policy("pi05", "openpi:pi05_libero", "libero_goal", 5, "cuda")
    hp = HeadPatcher(policy)
    model = policy.model
    nshape = (model.config.chunk_size, model.config.max_action_dim)
    h_exec = 10
    log(f"{len(pairs)} pairs, {len(rows)} rows (V {sum(r['site'] == 'V' for r in rows)}, "
        f"E {sum(r['site'] == 'E' for r in rows)})")
    wire_cache: dict[str, Any] = {}
    for pi, pr in enumerate(pairs):
        fo = od / "pairs" / f"{pr['id']}.npz"
        if fo.exists() and not args.smoke:
            continue
        t0 = time.time()
        if topk:
            frames = (long_frames(pr["a"], 10, 2, OUT / "frames_long" / "self_i5_9", 5) if pr["suite"] == "libero_10"
                      else [f for f in frames_for(PHASE30, pr["suite"], pr["a"], 10, 2, 0) if f["init"] >= 5])
        else:
            frames = (long_frames(pr["a"], 5, 2) if pr["suite"] == "libero_10"
                      else frames_for(PHASE30, pr["suite"], pr["a"], 5, 2, 0))
        frames = [f for f in frames if f["phase"] == "pre"]
        if args.limit_frames:
            frames = frames[: args.limit_frames]
        R: dict[str, list] = {k: [] for k in ("proj", "proj50", "act", "base", "vmed", "dist", "proj_I")}
        chks: list[dict] = []
        for fi, fr in enumerate(frames):
            if fr["wire"] not in wire_cache:
                with np.load(fr["wire"]) as z:
                    wire_cache[fr["wire"]] = {k: z[k] for k in ("image", "image2", "state")}
            d = wire_cache[fr["wire"]]
            c = fr["call"]
            img = torch.from_numpy(d["image"][c]).permute(2, 0, 1).float().div(255)
            img2 = torch.from_numpy(d["image2"][c]).permute(2, 0, 1).float().div(255)
            st = torch.from_numpy(d["state"][c]).float()

            def make_batch(sents: list[str], img=img, img2=img2, st=st) -> dict:
                n = len(sents)
                return pre({"observation.images.image": img[None].repeat(n, 1, 1, 1),
                            "observation.images.image2": img2[None].repeat(n, 1, 1, 1),
                            "observation.state": st[None].repeat(n, 1), "task": list(sents)})

            noise = noise_for(np.array([fr["ep_key"]]), np.array([c]), nshape, 0).cuda()
            tf = time.time()
            res = screen_frame(hp, rows, make_batch, (pr["instr_a"], pr["instr_b"]), noise, h_exec,
                               v_chunk=args.v_chunk, e_chunk=args.e_chunk, extra_checks=(fi == 0))
            if args.smoke:
                log(f"frame {fi}: {time.time() - tf:.1f}s, dist {res['dist']:.3f}, proj_I {res['proj_I']:.3f}, "
                    f"checks {res['chk']}, mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
            for k in R:
                R[k].append(res[k])
            chks.append(res["chk"])
        if args.smoke:
            nm = [r["name"] for r in rows]
            P = np.stack(R["proj"])
            num = (P * np.array(R["dist"])[:, None] ** 2).sum(0) / (np.array(R["dist"]) ** 2).sum()
            for k in [x for x in ("V:none", "V:all", "E:none", "E:all", "sE:W12-15", "nV:W4-7", "sV:W4-7", "sE:L14",
                                  "nE:L14", "sE:top2", "sE:lay2", "sV:top8", "sV:lay8") if x in nm]:
                log(f"  {k:10s} pooled proj {num[nm.index(k)]:+.3f}")
            top = np.argsort(-num)[:12]
            log("  top rows: " + ", ".join(f"{nm[i]} {num[i]:+.2f}" for i in top))
            return
        np.savez_compressed(fo, meta=json.dumps(pr), frames=json.dumps(frames), chk=json.dumps(chks),
                            **{k: np.array(v) for k, v in R.items()})
        cmax = {k: max(c[k] for c in chks) for k in ("V:none", "V:all", "E:none", "E:all")}
        log(f"{pi + 1}/{len(pairs)} {pr['id']} ({pr['set']}): {len(frames)} frames {time.time() - t0:.0f}s; "
            f"proj_I {np.median(R['proj_I']):.2f}; check max " + " ".join(f"{k} {v:.1e}" for k, v in cmax.items()))


# ------------------------------------------------------------------ summary


SET_ORDER = ("train", "compose", "object", "long_nat", "long_90", "long", "all")


def pair_scores(od: Path) -> tuple[list[str], list[dict], dict[str, np.ndarray]]:
    """Per pair and row: frames pooled as Σ_f proj_f ‖d_f‖² / Σ_f ‖d_f‖² (= Σ⟨e, d⟩ / Σ‖d‖²), also for the 50-step chunk,
    the kv_img reference proj_I and the image-value mediator."""
    names = json.loads((od / "rows.json").read_text())
    metas, out = [], {k: [] for k in ("proj", "proj50", "proj_I", "vmed", "chk")}
    for f in sorted((od / "pairs").glob("*.npz")):
        with np.load(f) as z:
            w = z["dist"].astype(np.float64) ** 2
            metas.append(json.loads(str(z["meta"])))
            out["proj"].append((z["proj"] * w[:, None]).sum(0) / w.sum())
            out["proj50"].append(z["proj50"].mean(0))  # 50-step chunk: d differs, plain frame mean (secondary)
            out["proj_I"].append(float((z["proj_I"] * w).sum() / w.sum()))
            out["vmed"].append((z["vmed"] * w[:, None, None]).sum(0) / w.sum())
            out["chk"].append(json.loads(str(z["chk"])))
    arr = {k: np.array(v) for k, v in out.items() if k != "chk"}
    arr["chk"] = out["chk"]
    return names, metas, arr


def set_index(metas: list[dict]) -> dict[str, np.ndarray]:
    sets = np.array([m["set"] for m in metas])
    idx = {s: np.nonzero(sets == s)[0] for s in SET_ORDER if (sets == s).any()}
    idx["long"] = np.nonzero(np.isin(sets, ["long_nat", "long_90"]))[0]
    idx["all"] = np.arange(len(metas))
    return {s: idx[s] for s in SET_ORDER if s in idx and len(idx[s])}


def boot(S: np.ndarray, draws: int, rng: np.random.Generator, block: int = 250) -> tuple[np.ndarray, np.ndarray]:
    """Pair bootstrap of the mean of each column of S (pairs × rows): 2.5 / 97.5 percentiles (one resample of pairs
    per draw, shared by every row)."""
    n = S.shape[0]
    means = np.empty((draws, S.shape[1]), np.float32)
    for b0 in range(0, draws, block):
        ii = rng.integers(0, n, (min(block, draws - b0), n))
        means[b0:b0 + len(ii)] = S[ii].mean(1)
    return np.percentile(means, 2.5, axis=0), np.percentile(means, 97.5, axis=0)


def parse_name(nm: str) -> dict:
    kind, rest = nm.split(":", 1)
    r = dict(kind=kind, layer=None, head=None, window=None)
    if rest.startswith("L") and "h" in rest:
        r["layer"], r["head"] = map(int, rest[1:].split("h"))
    elif rest.startswith("L"):
        r["layer"] = int(rest[1:])
    elif rest.startswith("W"):
        r["window"] = rest[1:]
    return r


def heatmaps(df: Any, st: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    # diverging: red (toward A) · neutral gray at 0 · blue (toward B)
    cmap = LinearSegmentedColormap.from_list("div", ["#a3191a", "#ec4647", "#efefef", "#338ced", "#0e3d7e"])
    d = df[(df.set == st) & df["head"].notna()]
    panels = [("nV", "nV  head frozen (image ← text from A)"), ("sV", "sV  only this head open"),
              ("sE", "sE  only this expert head reads kv_img"), ("nE", "nE  this expert head reads A")]
    fig, axs = plt.subplots(1, 4, figsize=(15, 6.2), constrained_layout=True)
    vmax = max(float(d["mean"].abs().max()), 0.05)
    for ax, (k, title) in zip(axs, panels):
        m = np.full((N_LAYERS, N_HEADS), np.nan)
        sig = np.zeros((N_LAYERS, N_HEADS), bool)
        for _, r in d[d.kind == k].iterrows():
            m[int(r["layer"]), int(r["head"])] = r["mean"]
            sig[int(r["layer"]), int(r["head"])] = r.lo > 0 or r.hi < 0
        if k in ("nV", "nE"):  # necessity: plot the drop from the all-open reference
            ref = {"nV": "V:none", "nE": "E:all"}[k]
            m = m - float(df[(df.set == st) & (df.row == ref)]["mean"].iloc[0])
        im = ax.imshow(m, cmap=cmap, norm=TwoSlopeNorm(0.0, -vmax, vmax), aspect="auto")
        for L in range(N_LAYERS):
            for h in range(N_HEADS):
                if sig[L, h] and abs(m[L, h]) >= 0.02:
                    ax.text(h, L, f"{m[L, h]:+.2f}".replace("0.", "."), ha="center", va="center", fontsize=6.5,
                            color="#ffffff" if abs(m[L, h]) > 0.6 * vmax else "#222222")
        ax.set_title(title + ("\n(minus reference)" if k in ("nV", "nE") else "\n(proj)"), fontsize=9)
        ax.set_xticks(range(N_HEADS))
        ax.set_yticks(range(N_LAYERS))
        ax.set_xlabel("query head")
        ax.set_ylabel("layer")
        ax.tick_params(labelsize=7, color="#999999")
        for sp_ in ax.spines.values():
            sp_.set_color("#cccccc")
    fig.colorbar(im, ax=axs, shrink=0.6, label="proj toward B (0 = A, 1 = B); nV · nE: change from the all-open reference")
    n = int(d["pairs"].iloc[0]) if len(d) else 0
    fig.suptitle(f"T109 per-head activation patching, open-loop (pi05_libero), set {st}, {n} pairs; "
                 f"labels: CI excludes 0 and |value| ≥ .02", fontsize=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def libero_summary(args: argparse.Namespace) -> None:
    import pandas as pd

    od = OUT / "libero"
    so = od / "summary"
    so.mkdir(exist_ok=True)
    names, metas, A = pair_scores(od)
    sets = set_index(metas)
    rng = np.random.default_rng(SEED)
    rows = []
    for st, ii in sets.items():
        S = A["proj"][ii]
        lo, hi = boot(S, args.draws, rng)
        refI = A["proj_I"][ii]
        for j, nm in enumerate(names):
            rows.append(dict(set=st, row=nm, **parse_name(nm), pairs=len(ii), mean=float(S[:, j].mean()),
                             lo=float(lo[j]), hi=float(hi[j]), mean50=float(A["proj50"][ii, j].mean())))
        rows.append(dict(set=st, row="proj_I", kind="ref", layer=None, head=None, window=None, pairs=len(ii),
                         mean=float(refI.mean()), lo=np.nan, hi=np.nan, mean50=np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(so / "scores.csv", index=False)
    pd.DataFrame([dict(id=m["id"], set=m["set"], proj_I=A["proj_I"][i],
                       **{nm: A["proj"][i, j] for j, nm in enumerate(names) if ":" in nm and "h" not in nm.split(":")[1]})
                  for i, m in enumerate(metas)]).to_csv(so / "pair_layer_scores.csv", index=False)
    chk = {k: dict(max=float(max(c[0][k] for c in A["chk"])), median=float(np.median([c[0][k] for c in A["chk"]])))
           for k in ("V:none", "V:all", "E:none", "E:all", "Vall_kv_maxabs")}
    chk["note"] = ("frame-0 checks per pair: ‖a_row − reference‖ / ‖a_B − a_A‖ on the executed chunk (V:none, E:all vs "
                   "a_I; V:all, E:none vs a_A); Vall_kv_maxabs = image K/V with every edge frozen vs A. Vnone_v_rel is "
                   "not used: layer 0's image values do not depend on the text, so its (B − A) denominator is 0.")
    (so / "checks.json").write_text(json.dumps(chk, indent=1))
    np.savez_compressed(so / "vmed.npz", names=np.array([n for n in names if n.split(":")[0] in ("nV", "sV", "V")]),
                        vmed=A["vmed"], sets=json.dumps({k: v.tolist() for k, v in sets.items()}))
    (so / "meta.json").write_text(json.dumps(dict(draws=args.draws, seed=SEED, unit="pair",
                                                  sets={k: len(v) for k, v in sets.items()},
                                                  score="frames pooled: Σ proj_f ‖d_f‖² / Σ ‖d_f‖²")))
    for st in ("train", "object", "all"):
        if st in sets:
            heatmaps(df, st, so / f"heads_{st}.png")
    with pd.option_context("display.width", 200, "display.max_rows", 300):
        ref = df[df["head"].isna()]
        for st in ("train", "object", "compose", "long", "all"):
            if st not in sets:
                continue
            d = ref[ref.set == st]
            print(f"== {st} ({len(sets[st])} pairs)")
            print(d[["row", "mean", "lo", "hi"]].round(3).to_string(index=False))
            for k in ("sV", "sE", "nV", "nE"):
                h = df[(df.set == st) & (df.kind == k) & df["head"].notna()]
                h = h.sort_values("mean", ascending=k in ("nV", "nE")).head(8)
                print(f"  top {k}: " + ", ".join(f"{r["row"].split(':')[1]} {r['mean']:+.3f} [{r.lo:+.2f},{r.hi:+.2f}]"
                                                for _, r in h.iterrows()))



def libero_topk_summary(args: argparse.Namespace) -> None:
    """Stage 2 summary: per set, pair means (pair bootstrap, seed 109) of the top-k rows and their layer references;
    ratio_k = mean(s·:top k) / mean(s·:lay k) (sufficiency; bootstrap of the ratio of means over the same pair
    resamples) and the necessity share (ref − mean(n·:top k)) / (ref − mean(n·:lay k)), ref = V:none / E:all.
    k* (Goal train, per site) = smallest k with ratio_k ≥ 0.8 (point estimate; the CI lower end is reported too)."""
    import pandas as pd

    od = OUT / "libero_topk"
    so = od / "summary"
    so.mkdir(exist_ok=True)
    names, metas, A = pair_scores(od)
    col = {n: j for j, n in enumerate(names)}
    sets = set_index(metas)
    rng = np.random.default_rng(SEED)
    rows, kst = [], {}
    for st, ii in sets.items():
        S = A["proj"][ii]
        n = len(ii)
        means = np.empty((args.draws, S.shape[1]), np.float64)
        for b0 in range(0, args.draws, 250):
            jj = rng.integers(0, n, (min(250, args.draws - b0), n))
            means[b0:b0 + len(jj)] = S[jj].mean(1)
        mu = S.mean(0)
        for nm, j in col.items():
            rows.append(dict(set=st, row=nm, pairs=n, mean=mu[j], lo=np.percentile(means[:, j], 2.5),
                             hi=np.percentile(means[:, j], 97.5)))
        for site, ref in (("V", "V:none"), ("E", "E:all")):
            for k in TOPK:
                t, l_ = col[f"s{site}:top{k}"], col[f"s{site}:lay{k}"]
                rb = means[:, t] / means[:, l_]
                nt, nl, r0 = col[f"n{site}:top{k}"], col[f"n{site}:lay{k}"], col[ref]
                nb = (means[:, r0] - means[:, nt]) / (means[:, r0] - means[:, nl])
                rows.append(dict(set=st, row=f"ratio_s{site}_k{k}", pairs=n, mean=mu[t] / mu[l_],
                                 lo=np.percentile(rb, 2.5), hi=np.percentile(rb, 97.5)))
                rows.append(dict(set=st, row=f"share_n{site}_k{k}", pairs=n,
                                 mean=(mu[r0] - mu[nt]) / (mu[r0] - mu[nl]),
                                 lo=np.percentile(nb, 2.5), hi=np.percentile(nb, 97.5)))
    df = pd.DataFrame(rows)
    df.to_csv(so / "scores.csv", index=False)
    tr = df[df.set == "train"].set_index("row")
    for site in ("V", "E"):
        ks = [k for k in TOPK if tr.loc[f"ratio_s{site}_k{k}", "mean"] >= 0.8]
        ks_lo = [k for k in TOPK if tr.loc[f"ratio_s{site}_k{k}", "lo"] >= 0.8]
        kst[site] = dict(k_star=min(ks) if ks else None, k_star_ci_lower=min(ks_lo) if ks_lo else None,
                         closed_loop=bool(ks))
    rank = json.loads((od / "topk_rank.json").read_text())
    (so / "decision.json").write_text(json.dumps(dict(
        rule="smallest k with mean(top k) / mean(layers of those heads) ≥ 0.8 on Goal train (point estimate); "
             "no k → 'distributed', no closed-loop (person 12-31)", k=kst, rank=rank,
        draws=args.draws, seed=SEED, sets={k: len(v) for k, v in sets.items()}), indent=1))
    chk = {k: dict(max=float(max(c[0][k] for c in A["chk"])), median=float(np.median([c[0][k] for c in A["chk"]])))
           for k in ("V:none", "V:all", "E:none", "E:all", "Vall_kv_maxabs")}
    (so / "checks.json").write_text(json.dumps(chk, indent=1))
    with pd.option_context("display.width", 200, "display.max_rows", 400):
        for st in ("train", "object", "compose", "long", "all"):
            if st in sets:
                print(f"== {st} ({len(sets[st])} pairs)")
                print(df[df.set == st][["row", "mean", "lo", "hi"]].round(3).to_string(index=False))
    print(json.dumps(kst))
    print(json.dumps(chk))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("libero")
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--pairs", default="")
    p.add_argument("--limit-pairs", type=int, default=0)
    p.add_argument("--limit-frames", type=int, default=0)
    p.add_argument("--v-layers", default="0-17")
    p.add_argument("--e-layers", default="0-17")
    p.add_argument("--v-chunk", type=int, default=24)
    p.add_argument("--e-chunk", type=int, default=64)
    p.add_argument("--smoke", action="store_true", help="print timings / checks / top rows, write nothing")
    p.add_argument("--stage", default="screen", choices=("screen", "topk"))
    p = sub.add_parser("libero-summary")
    p.add_argument("--draws", type=int, default=10_000)
    p = sub.add_parser("libero-topk-summary")
    p.add_argument("--draws", type=int, default=10_000)
    a = ap.parse_args()
    {"libero": libero, "libero-summary": libero_summary, "libero-topk-summary": libero_topk_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
