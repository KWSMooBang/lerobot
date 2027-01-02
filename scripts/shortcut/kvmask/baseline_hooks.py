"""Training-free guidance baselines for π0.5 (lerobot PI05Pytorch), re-implemented from their papers / code.

SC_GUIDE='{"contrastflow": {...}}' or '{"writeback": {...}}' (guide_hooks.guide_from_env routes them here).

ContrastFlow (Dalal et al., arXiv 2612.27445; github.com/dwipddalal/ContrastFlow @aff7bd5, contrastflow/guidance.py):
  per policy call, read the prompt-token → image-token attention of the prefix at VLM layer `layer` (12; mean over
  the 8 heads and the natural-language prompt tokens), per camera (agent, wrist) remove the attention-sink
  ("register") positions and spikes, blur (their sinks.clean_map), box-smooth 5×5 and take the top `rho` (15 %) tokens;
  re-encode the prefix with those tokens' INPUT embeddings zeroed (pad mask / positions unchanged) → KV⁻. Flow:
  10 Euler steps, step 0 unguided, then v = v⁺ + ω (v⁺ − v⁻) on all 32 action dims (ω = 2, LIBERO-PRO setting).
  {"contrastflow": {"omega": 2.0, "rho": 0.15, "layer": 12, "cameras": [0, 1], "zero_init_k": 1,
                    "register": "<register_masks_*.pt>"}}

Instruction write-back (Lin et al., arXiv 2612.14234; no code released): the prefix is encoded twice, with the
  instruction l and with a neutral prompt l0 (`neutral_prompt`, the paper's rule written as code and checked
  against its Tables 9 / 10); per layer the image-token rows of both cameras are differenced, Δ = KV(o, l)_I −
  KV(o, l0)_I, and the expert reads the l0 cache with the image rows set to KV(o, l0)_I + s Δ (K and V, all layers;
  layer 0 has Δ = 0), s = r / m, m = median over layers ℓ ≥ 1 of the RMS of ΔK_ℓ over the image tokens and head
  dims (per sample, uncapped), r = 0.45. Text rows and pad mask are those of the l0 pass. l0 == l → unsteered.
  {"writeback": {"r": 0.45}}
"""

from __future__ import annotations

import copy
import re
import sys
from collections import defaultdict
from typing import Any

import torch
import torch.nn.functional as F

CF_ROOT = "/data3/woosung/ext/ContrastFlow"
NEWLINE_ID = 108
N_IMG_TOK = 256

# ── instruction write-back: neutral prompt ─────────────────────────────────────

MOVE_VERBS = ("pick up", "put", "place", "push", "pull", "move", "lift", "stack", "take", "grasp", "slide",
              "rotate", "bring", "pick", "select", "insert", "pour", "hang", "drop")
STOP = {"and", "in", "on", "into", "onto", "to", "of", "it", "inside", "next", "from", "between", "at", "with",
        "under", "behind", "near", "the", "a", "an", "upwards", "downwards", "up", "down", "left", "right", "over",
        "towards", "toward", "beside", "above", "below", "out", "off", "then", "back", "forward"}
POS_MOD = {"middle", "top", "bottom", "back", "left", "right", "front", "center", "upper", "lower"}
COLOURS = {"yellow", "white", "red", "black", "blue", "green", "orange", "brown", "grey", "gray", "pink",
           "purple"}
LOCATE = r"(?:on|in|next to|between|from|at|under|near|inside|beside|behind|in front of)"


def _strip_pos_mods(words: list[str]) -> list[str]:
    """Drop a positional modifier between an article and a noun ("the middle drawer" → "the drawer"); keep
    "on top of", "to the front of", "to the right of" (followed by "of")."""
    out = []
    for i, w in enumerate(words):
        prev = out[-1] if out else None
        nxt = words[i + 1] if i + 1 < len(words) else None
        if w in POS_MOD and prev in ("the", "a") and nxt is not None and nxt not in STOP:
            continue
        out.append(w)
    return out


def _np_end(words: list[str], i: int) -> int:
    """Index after the noun phrase starting at i (no article): content words, colour 'and' colour joined."""
    j = i
    while j < len(words):
        w = words[j]
        if w not in STOP:
            j += 1
        elif (w == "and" and j > i and all(x in COLOURS for x in words[i:j]) and j + 1 < len(words)
              and words[j + 1] not in STOP):
            j += 1
        else:
            break
    return j


def neutral_prompt(instruction: str) -> str:
    """The write-back paper's neutral prompt l0 as a rule (its Tables 9 / 10 and LIBERO-Spatial / -Object text):
    the object a motion verb acts on becomes "object" ("both the A and the B" → "both the objects"), except a picked
    object followed by a locating phrase, where the phrase is dropped and the noun kept ("pick up the black bowl
    next to the plate and place it on the plate" → "pick up the black bowl and place it on the plate"); positional
    modifiers of nouns are dropped. Instructions with nothing to neutralize come back unchanged."""
    text = " ".join(re.findall(r"[a-z]+", instruction.lower().replace("_", " ")))
    m = re.match(rf"^(pick up|pick|grab|take) the (.+?) (?:not )?{LOCATE} .* and (place|put) it (.+)$", text)
    if m and len(m.group(2).split()) <= 3 and not set(m.group(2).split()) & STOP:
        return " ".join(_strip_pos_mods(f"{m.group(1)} the {m.group(2)} and {m.group(3)} it {m.group(4)}".split()))
    words = _strip_pos_mods(text.split())
    out: list[str] = []
    i = 0
    while i < len(words):
        verb = next((v for v in MOVE_VERBS if words[i:i + len(v.split())] == v.split()), None)
        if verb is None:
            out.append(words[i])
            i += 1
            continue
        n = len(verb.split())
        out += words[i:i + n]
        i += n
        if i < len(words) and words[i] == "both":
            out.append("both")
            i += 1
            art = i < len(words) and words[i] == "the"
            i += int(art)
            j = _np_end(words, i)
            if j < len(words) and words[j] == "and" and art:  # both the A and the B
                k = j + 1 + int(j + 1 < len(words) and words[j + 1] == "the")
                j = _np_end(words, k)
                out += ["the", "objects"]
            else:  # both moka pots
                out += (["the"] if art else []) + ["objects"]
            i = j
            continue
        if i < len(words) and words[i] in ("the", "a", "an"):
            j = _np_end(words, i + 1)
            if j > i + 1:
                out += ["the", "object"]
                i = j
    return " ".join(out)


# ── ContrastFlow: evidence-token selection (their guidance.py / sinks.py) ──────

def _cf_modules() -> Any:
    if CF_ROOT not in sys.path:
        sys.path.insert(0, CF_ROOT)
    from contrastflow import sinks

    return sinks


def top_fraction_mask(attn_2d: torch.Tensor, rho: float, smooth_k: int = 5) -> torch.Tensor:
    a = attn_2d.float()[None, None]
    a = F.avg_pool2d(a, kernel_size=smooth_k, stride=1, padding=smooth_k // 2)[0, 0]
    thr = torch.quantile(a, round(1.0 - rho, 12)).item()
    return a >= thr


def query_positions(tokens: torch.Tensor, masks: torch.Tensor, off: int) -> list[int]:
    """Prefix positions of the natural-language prompt tokens: no BOS / pad / closing newline."""
    out = []
    for j, (t, m) in enumerate(zip(tokens.tolist(), masks.tolist(), strict=True)):
        if m and t > 2 and t != NEWLINE_ID:
            out.append(off + j)
    return out


# ── hooks ──────────────────────────────────────────────────────────────────────

def attach_baseline(policy: Any, spec: dict[str, Any]) -> dict[str, Any]:
    from common import load_tokenizer
    from transformers.models.gemma.modeling_gemma import apply_rotary_pos_emb

    from lerobot.policies.common.flow_matching import euler_integrate
    from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks

    model = policy.model
    pwe = model.paligemma_with_expert
    lm = pwe.paligemma.model.language_model
    tk = load_tokenizer()
    stats: dict[str, float] = defaultdict(float)
    cf, wb = spec.get("contrastflow"), spec.get("writeback")
    assert (cf is None) != (wb is None), "one of contrastflow / writeback"
    st: dict[str, Any] = {}

    if cf is not None:
        sinks = _cf_modules()
        reg = sinks.load_register_masks(cf["register"])
        omega, rho, layer = float(cf.get("omega", 2.0)), float(cf.get("rho", 0.15)), int(cf.get("layer", 12))
        cams, zk = tuple(cf.get("cameras", (0, 1))), int(cf.get("zero_init_k", 1))

        def attn_hook(m: Any, args: tuple, kwargs: dict) -> None:
            if not st.get("want_attn"):
                return
            hs = args[0] if args else kwargs["hidden_states"]
            q = m.q_proj(hs).view(*hs.shape[:-1], -1, m.head_dim).transpose(1, 2)
            k = m.k_proj(hs).view(*hs.shape[:-1], -1, m.head_dim).transpose(1, 2)
            cos, sin = kwargs["position_embeddings"]
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            k = k.repeat_interleave(q.shape[1] // k.shape[1], 1)
            logits = (q.float() @ k.float().transpose(-1, -2)) * m.scaling + kwargs["attention_mask"].float()
            st["attn"] = logits.softmax(-1)  # (B, H, P, P)

        st["handle"] = lm.layers[layer].self_attn.register_forward_pre_hook(attn_hook, with_kwargs=True)

    def prefix_kv(embs: Any, pad: Any, att: Any) -> Any:
        att4 = model._prepare_attention_masks_4d(make_att_2d_masks(pad, att),
                                                 dtype=embs.dtype if model.use_typed_attention_masks else None)
        lm.config._attn_implementation = "eager"
        _, kv = pwe.forward(attention_mask=att4, position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None,
                            inputs_embeds=[embs, None], use_cache=True)
        return kv

    def flow(noise: Any, num_steps: int, vel: Any) -> Any:
        return euler_integrate(vel, noise, num_steps, step_aware=True)

    def neutral_tokens(tokens: Any, masks: Any) -> tuple[Any, Any, list[bool]]:
        L = tokens.shape[1]
        ids0, m0, changed = [], [], []
        for i in range(tokens.shape[0]):
            ids = tokens[i][masks[i].bool()].tolist()
            text = tk.decode(ids[1:]).strip()
            l0 = neutral_prompt(text)
            changed.append(l0 != " ".join(re.findall(r"[a-z]+", text.lower().replace("_", " "))))
            st.setdefault("pairs", {})[text] = l0
            n = (tk(l0, add_special_tokens=True)["input_ids"] + tk.encode("\n", add_special_tokens=False))[:L]
            ids0.append(n + [0] * (L - len(n)))
            m0.append([True] * len(n) + [False] * (L - len(n)))
        return (torch.tensor(ids0, device=tokens.device, dtype=tokens.dtype),
                torch.tensor(m0, device=masks.device, dtype=masks.dtype), changed)

    def sample(images: Any, img_masks: Any, tokens: Any, masks: Any, states: Any = None, state_masks: Any = None,
               noise: Any = None, num_steps: Any = None, **kw: Any) -> Any:
        num_steps = num_steps or model.config.num_inference_steps
        B = tokens.shape[0]
        if noise is None:
            noise = model.sample_noise((B, model.config.chunk_size, model.config.max_action_dim), tokens.device)
        noise = noise.to(device=tokens.device, dtype=torch.float32)
        embs, pad, att = model.embed_prefix(images, img_masks, tokens, masks, states, state_masks)
        P, off = pad.shape[1], pad.shape[1] - tokens.shape[1]
        stats["calls"] += 1
        if cf is not None:
            st["want_attn"] = True
            kv = prefix_kv(embs, pad, att)
            st["want_attn"] = False
            attn = st.pop("attn")
            keep = torch.ones(B, P, dtype=torch.bool, device=pad.device)
            for b in range(B):
                q = query_positions(tokens[b].cpu(), masks[b].cpu(), off)
                row = attn[b][:, q, :].float().mean((0, 1)).cpu()  # (P,)
                for c in cams:
                    s, e = c * N_IMG_TOK, (c + 1) * N_IMG_TOK
                    clean = sinks.clean_map(row[s:e], reg[c], 2.0, 15, 0.8)
                    sel = top_fraction_mask(clean, rho).flatten()
                    keep[b, s:e] &= ~sel.to(pad.device)
                    stats["cf_deleted"] += float(sel.sum())
            kv_neg = prefix_kv(embs * keep[..., None].to(embs.dtype), pad, att)

            def vel(x: Any, t: Any, step: int) -> Any:
                vp = model.denoise_step(prefix_pad_masks=pad, past_key_values=kv, x_t=x, timestep=t)
                if step < zk:
                    return vp
                vn = model.denoise_step(prefix_pad_masks=pad, past_key_values=kv_neg, x_t=x, timestep=t)
                stats["cf_dv"] += float((vp - vn).norm(dim=-1).mean())
                stats["cf_guided_steps"] += 1
                return vp + omega * (vp - vn)

            return flow(noise, num_steps, vel)
        # write-back
        kv = prefix_kv(embs, pad, att)
        tok0, m0, changed = neutral_tokens(tokens, masks)
        emb0, pad0, att0 = model.embed_prefix(images, img_masks, tok0, m0, states, state_masks)
        kv0 = prefix_kv(emb0, pad0, att0)
        img = pad.clone()
        img[:, off:] = False  # image rows of every real camera (the padded camera has pad False)
        nL = len(kv.layers)
        rms = torch.stack([(kv.layers[L].keys.float() - kv0.layers[L].keys.float()).pow(2).mean(-1).mean(1)
                           .mul(img).sum(-1).div(img.sum(-1)).sqrt() for L in range(1, nL)], 0)  # (L-1, B)
        m = rms.median(0).values
        s = torch.where(torch.tensor(changed, device=m.device) & (m > 0), float(wb.get("r", 0.45)) / m.clamp(min=1e-12),
                        torch.zeros_like(m))
        out = copy.deepcopy(kv0)
        col = img[:, None, :, None]
        for L in range(nL):
            for name in ("keys", "values"):
                a, b0 = getattr(kv.layers[L], name).float(), getattr(kv0.layers[L], name).float()
                w = b0 + s[:, None, None, None] * (a - b0)
                setattr(out.layers[L], name, torch.where(col, w.to(getattr(kv0.layers[L], name).dtype),
                                                          getattr(kv0.layers[L], name)))
        unsteered = ~torch.tensor(changed, device=pad.device)
        if bool(unsteered.any()):  # l0 == l: the plain policy (own cache / pad mask)
            for L in range(nL):
                for name in ("keys", "values"):
                    sel = unsteered[:, None, None, None]
                    setattr(out.layers[L], name, torch.where(sel, getattr(kv.layers[L], name),
                                                              getattr(out.layers[L], name)))
            pad0 = torch.where(unsteered[:, None], pad, pad0)
        stats["wb_scale"] += float(s.sum())
        stats["wb_steered"] += float(sum(changed))

        def vel_wb(x: Any, t: Any, step: int) -> Any:
            return model.denoise_step(prefix_pad_masks=pad0, past_key_values=out, x_t=x, timestep=t)

        return flow(noise, num_steps, vel_wb)

    orig = model.sample_actions
    model.sample_actions = sample

    def detach() -> None:
        model.sample_actions = orig
        if "handle" in st:
            st["handle"].remove()

    policy._guide_detach = detach
    return {"stats": stats, "spec": spec, "state": st}
