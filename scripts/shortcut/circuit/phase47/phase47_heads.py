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


def long_frames(a: int, inits: int, n_pre: int) -> list[dict]:
    """Pre-grasp calls of the Long self runs (frames_long/self, condition C0 = the task's own instruction)."""
    root = OUT / "frames_long" / "self"
    eps = {(e["task_id"], e["init_idx"]): e for e in map(json.loads, (root / "episodes.jsonl").read_text().splitlines())}
    out = []
    for i in range(inits):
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


def libero(args: argparse.Namespace) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch

    from collect import noise_for
    from common import load_policy
    from phase26_screen import frames_for

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    od = OUT / "libero"
    (od / "pairs").mkdir(parents=True, exist_ok=True)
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
            for k in ("V:none", "V:all", "E:none", "E:all", "sE:W12-15", "nV:W4-7", "sV:W4-7", "sE:L14", "nE:L14"):
                log(f"  {k:10s} pooled proj {num[nm.index(k)]:+.3f}")
            top = np.argsort(-num)[:12]
            log("  top rows: " + ", ".join(f"{nm[i]} {num[i]:+.2f}" for i in top))
            return
        np.savez_compressed(fo, meta=json.dumps(pr), frames=json.dumps(frames), chk=json.dumps(chks),
                            **{k: np.array(v) for k, v in R.items()})
        cmax = {k: max(c[k] for c in chks) for k in ("V:none", "V:all", "E:none", "E:all")}
        log(f"{pi + 1}/{len(pairs)} {pr['id']} ({pr['set']}): {len(frames)} frames {time.time() - t0:.0f}s; "
            f"proj_I {np.median(R['proj_I']):.2f}; check max " + " ".join(f"{k} {v:.1e}" for k, v in cmax.items()))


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
    a = ap.parse_args()
    {"libero": libero}[a.cmd](a)


if __name__ == "__main__":
    main()
