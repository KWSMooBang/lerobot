"""KV-masking guidance (inference only): steer the flow-matching velocity away from / toward what chosen prefix KV
cells contribute, as in classifier-free / pathway guidance (PSG, arXiv 2611.32206; CAG).

At each denoising step the action expert runs once as usual (v) and once per guidance term with chosen prefix columns
removed from its attention at chosen layers (v_i, same x_t, same cache: only the expert pass is repeated):
    ṽ = v + Σ_i w_i (v − v_i)          on the first `dims` action dims (6 = LIBERO motion; gripper unchanged)
w_i > 0 amplifies what the masked cells contribute, w_i < 0 moves away from it (w = −1 gives v_i itself).
A term masks either fixed cells ({"region", "layers"} list, regions as ko_hooks: cam1 · cam2 · img · instr · text ·
textrest) or, with "thresh": θ, the (region × layer) cells whose influence share at this step and sample is ≥ θ:
influence E = action-token attention mass on the region (mean over heads and action rows) × mean ‖v‖ of its keys'
values (the E_attn estimator of stage 0-c, top-cell agreement with the true knockout effect 0.86), share = E / Σ E over
`thresh_regions` × all 18 layers; "cum": X instead picks the largest cells until their shares sum to ≥ X, "topk": k
the k largest; "keep": true masks everything BUT the chosen cells (keep-only pass: w −1 = replace v by the velocity
computed from the chosen cells alone, w −2 = extrapolate past it); with "prefix" and "swap_cells": true the chosen
cells are not masked but read from the term's alt prefix KV (e.g. rows img → cols instr blocked in the VLM: the
instruction-blind version of just those cells; cell-local instruction contrast) (model-agnostic: π0's influence is flatter than π0.5's, top cell ≈ 4 % vs ≈ 15–30 %); with "below": true the cells whose share is < θ instead (inverse threshold: every
low-influence cell masked at once, so v − v_i is their joint contribution). The mass is computed from the unmasked pass's own q / k (eager, extra matmul).

SC_GUIDE='<json>' (attached by common.load_policy):
  {"terms": [{"mask": [{"region": "cam2", "layers": [14]}], "w": 1.0},
             {"thresh": 0.1, "w": -0.5, "thresh_regions": ["cam1", "cam2", "instr", "textrest"]}],
   "steps": [5, 6, 7, 8, 9],     # optional: denoising steps (0 = first, pure noise) where guidance applies;
                                  # a term's own "steps" overrides it for that term
   "dims": 6}                     # optional, default 6
A term may also carry "prefix": [{"rows": region, "cols": region}, ...]: its masked pass then reads a second prefix KV
cache, recomputed with those (row token → column token) reads blocked inside the VLM (PaliGemma prefix pass):
  instruction-free velocity term:     {"prefix": [{"rows": "all", "cols": "text"}], "mask": [{"region": "text", "layers": all}]}
  PSG grounding cut (v_g):            {"prefix": [{"rows": "cam1", "cols": "name"}]}       (w = a = 5)
  PSG direct cut (v_d):               {"mask": [{"region": "text", "layers": all}]}       (w = −b = −1)
Extra regions here: "all" (every prefix token), "name" (tokens of every noun phrase of the instruction, PSG's rule).
PSG's direct cut reads "every prompt token from <bos> to the closing newline" = region "text".
"cag": {"omega": ω} (top level, alone or with terms): CAG as released (Fang et al. 2026; PSG's adapter): a second
full sample with the prompt masked out (token mask all zero), same noise, then a = a_u + ω (a_c − a_u) on all dims.
Works for π0.5 and π0 (lerobot PI0Policy: same PaliGemma + Gemma expert; π0's suffix starts with a state token,
which the mass leaves out: only the last chunk_size rows are read).
Controls: top-level "vscale": s scales v's motion dims by s (one pass; with "steps"); a term "rand": k picks k
uniformly random cells (seeded generator, "seed") instead of thresh. A thresh / cum / topk term with "measure": "read"
scores a cell by ‖Σ_{j∈cell} a_j v_j‖ (per head and action row, before o_proj; VLA-MI phase40: rank 0.80 vs eattn 0.78,
top-1 0.80 vs 0.64) instead of mass × mean ‖v‖.
Top-level "keep_only": [{"region": r, "layers": [...]}, ...] (no terms): one plain pass per denoising step (all steps,
or "steps") in which the action expert reads ONLY those prefix KV cells; every other prefix column of every layer is
masked (e.g. wrist L12-15 only: {"keep_only": [{"region": "cam2", "layers": [12, 13, 14, 15]}]}).
With "terms" as well, that keep-only pass is the base velocity v and every term's pass keeps the same mask (plus
its own "mask" cells) and reads its alt prefix KV if it has "prefix": ṽ = v + Σ w (v − v_i), e.g. wrist-only base,
term = wrist rows blocked from cam1 / text in the VLM: {"keep_only": [cam2 all], "terms": [{"prefix": [{"rows":
"cam2", "cols": "cam1"}, {"rows": "cam2", "cols": "text"}], "w": 2}]}.
A term with "ref": "full" uses the full-KV expert as its reference: ṽ = v_keep + w (v_full − v_i) (v_i: full KV of
the term's alt prefix, no keep-only mask), e.g. every cross-modality read blocked in the VLM.
SC_GUIDE_LOG=<path>: call counts and, for thresh terms, how often each (region, layer) cell was masked.
"""

from __future__ import annotations

import atexit
import inspect
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from ko_hooks import REGIONS, region_masks

N_LAYERS = 18
EXTRA_REGIONS = ("all", "name", "bos", "content", "target", "textnb", "textnotgt", "rel", "sink", "tc")
# "sink": <bos> + the last text token ("\n"); "tc": every other text token (spec v3 IDX_SINK / IDX_TC)
# "target": the tokens of the instruction's FIRST noun phrase (the manipulated object: "alphabet soup", "black bowl")
# "content": the instruction tokens minus pure function words (dual-view spec 2.2; spatial words / verbs stay in)
FUNCTION_WORDS = {"the", "a", "an", "and", "it", "of", "to"}
# PSG's name rule (github.com/QZhang2111/psg psg/name_rule.py, REVISION name-rule-2): the name = every noun phrase.
CLOSED_CLASS = {
    "and", "in", "on", "into", "onto", "to", "of", "it", "inside", "next", "from", "between", "at", "with", "under",
    "behind", "near", "the", "a", "an", "place", "put", "pick", "up", "close", "turn", "open", "push", "not", "both",
}
POSITIONAL = {"top", "front", "back", "left", "right", "center", "middle", "bottom", "side"}
COLOURS = {"yellow", "white", "red", "black", "blue", "green", "orange", "brown", "grey", "gray"}


def noun_phrases(instruction: str) -> list[str]:
    """Every noun phrase of the instruction, in order, lower case (PSG name-rule-2, verbatim logic)."""
    words = re.findall(r"[a-z]+", instruction.lower())
    found, i = [], 0
    while i < len(words):
        nxt = words[i + 1] if i + 1 < len(words) else None
        opens = words[i] == "the" or (words[i] in ("both", "from") and nxt is not None and nxt not in CLOSED_CLASS)
        if not opens:
            i += 1
            continue
        j, phrase = i + 1, []
        while j < len(words):
            if words[j] not in CLOSED_CLASS:
                phrase.append(words[j])
            elif (words[j] == "and" and phrase and all(w in COLOURS for w in phrase)
                  and j + 1 < len(words) and words[j + 1] not in CLOSED_CLASS):
                phrase.append("and")
            else:
                break
            j += 1
        positional = len(phrase) == 1 and phrase[0] in POSITIONAL and j < len(words) and words[j] == "of"
        if phrase and not positional:
            found.append(" ".join(phrase))
        i = j
    return found


def content_mask(instr: Any, tk: Any, tokens: Any, masks: Any, plen: int) -> Any:
    """(B, P) bool: the instruction tokens (region "instr": no <bos>, no newline) whose text is not a function word."""
    b, lt = tokens.shape
    out = instr.clone().cpu()
    off = plen - lt
    for i in range(b):
        n = int(masks[i].sum())
        for j in range(n):
            if out[i, off + j] and tk.decode([int(tokens[i, j])]).strip().lower() in FUNCTION_WORDS:
                out[i, off + j] = False
    return out


def name_mask(tk: Any, tokens: Any, masks: Any, plen: int, first_only: bool = False) -> Any:
    """(B, P) bool: prefix positions of the instruction's noun-phrase tokens (PSG's N), phrases matched left to right
    (first_only: the first phrase only = the target object)."""
    b, lt = tokens.shape
    out = torch.zeros((b, plen), dtype=torch.bool)
    off = plen - lt
    for i in range(b):
        ids = tokens[i][masks[i].bool()].tolist()
        text = tk.decode(ids[1:])
        low = text.lower()
        offs = tk(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        cursor = 0
        for ph in noun_phrases(text)[: 1 if first_only else None]:
            lo = low.find(ph, cursor)
            if lo < 0:
                continue
            hi = lo + len(ph)
            for j, (a, e) in enumerate(offs):
                if e > lo and a < hi and text[a:e].strip():
                    out[i, off + 1 + j] = True
            cursor = hi
    return out


def rel_mask(tk: Any, tokens: Any, masks: Any, plen: int) -> Any:
    """(B, P) bool: the relation phrase = the instruction tokens after the target noun phrase and before " and place"
    (e.g. "next to the ramekin", "in the top drawer of the wooden cabinet"); empty when there is none."""
    b, lt = tokens.shape
    out = torch.zeros((b, plen), dtype=torch.bool)
    off = plen - lt
    for i in range(b):
        ids = tokens[i][masks[i].bool()].tolist()
        text = tk.decode(ids[1:])
        low = text.lower()
        nps = noun_phrases(text)
        if not nps:
            continue
        lo = low.find(nps[0])
        ap = low.find(" and place", lo + len(nps[0])) if lo >= 0 else -1
        if ap < 0:
            continue
        hi = lo + len(nps[0])
        offs = tk(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        for j, (a, e) in enumerate(offs):
            if a >= hi and e <= ap and text[a:e].strip():
                out[i, off + 1 + j] = True
    return out


_ZERO_STATE: dict[str, Any] = {"st": None, "ecfg": None}
# smoke / calibration: set to a list to collect every vguide "cgate" conflict value d (per row and denoising step)
GATE_TRACE: list | None = None
# Per-row phase gate set by the policy server (serve/engine.py) before each batched call: list of bool, True = this
# row's episode has already issued its first gripper-close command (grasp phase). Used by spec "phase".
# "gripopen": list of bool, True = the row's last executed gripper command was open (action[6] <= 0; +1 = close),
# used by vguide "opengrip".
PHASE_ROWS: dict[str, Any] = {"grasped": None, "gripopen": None}
# spec "cam1_src": {"mode": "frozen" | "foreign" | "selfrec", "path": first-obs npz (foreign)}: the engine sets "mode" /
# "path" from the spec, puts each row's stored cam1 keys / values in "src" (None = keep) before a call and reads every
# row's own cam1 keys / values of that call's prefix pass from "rec" (the action expert's read only; the VLM prefix pass
# itself is unchanged)
CAM1_ROWS: dict[str, Any] = {"mode": None, "path": None, "src": None, "rec": None}
# offline analysis: set to {"layers": [16, 17], "out": []} to collect, with attn_log on, every call's per-head action-row
# attention probabilities on each row's text columns: dicts {"L", "k" (denoising step), "probs": [(H, rows, n_text)]}
ATTN_REC: dict | None = None
# offline analysis: set to {"prefixes": {name: [edits]}, "layers": [16, 17], "out": {}} to get, after every
# sample_actions prefix pass, out[name] = (keys, values) of the prefix cache on those layers (B, len(layers), Hkv, P, D)
# for the unedited pass ("normal") and each edited prefix pass (the expert's read is unchanged)
PREFIX_PROBE: dict | None = None


def _register_zero_reads() -> None:
    """Attention implementation "sc_zero_reads" (eager, then the (row, col) probabilities of the active guide's
    st["zops"][layer] (B, Q, K) bool set to 0 after the softmax, no renormalisation)."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.gemma.modeling_gemma import repeat_kv

    def zero_reads(module: Any, query: Any, key: Any, value: Any, attention_mask: Any, scaling: float,
                   dropout: float = 0.0, **kw: Any) -> Any:
        ks, vs = repeat_kv(key, module.num_key_value_groups), repeat_kv(value, module.num_key_value_groups)
        w = torch.matmul(query, ks.transpose(2, 3)) * scaling
        if attention_mask is not None:
            w = w + attention_mask
        w = torch.nn.functional.softmax(w, dim=-1, dtype=torch.float32)
        st = _ZERO_STATE["st"] or {}
        z = st.get("ezops" if module.config is _ZERO_STATE.get("ecfg") else "zops", {}).get(module.layer_idx)
        if z is not None:
            w = w.masked_fill(z[:, None, : w.shape[-2], : w.shape[-1]], 0.0)
        w = w.to(query.dtype)
        return torch.matmul(w, vs).transpose(1, 2).contiguous(), w

    ALL_ATTENTION_FUNCTIONS.register("sc_zero_reads", zero_reads)


def attach_guide(policy: Any, spec: dict[str, Any]) -> dict[str, Any]:
    from common import load_tokenizer
    from lerobot.policies.common.vla_utils import OPENPI_ATTENTION_MASK_VALUE

    model = policy.model
    expert = model.paligemma_with_expert.gemma_expert.model.layers
    vlm_layers = model.paligemma_with_expert.paligemma.model.language_model.layers
    assert vlm_layers[0].self_attn.config is not expert[0].self_attn.config, "VLM / expert share an attention config"
    _register_zero_reads()
    tk = load_tokenizer()
    terms = [dict(t) for t in spec.get("terms", [])]
    cag = spec.get("cag")
    # "chunk_guide": {"w", "prefix", "region" (cam2), "layers" (8-17), "attrs" (["values"]), "dims" (6)}: CAG-style
    # guidance on the final action chunk: a = a⁺ + w (a⁺ − a⁻) on the first `dims` dims (the rest = a⁺), a⁺ = the
    # plain sample (keep_only etc. as configured), a⁻ = a second full sample from the same noise whose expert reads,
    # on those region cells / layers, the `attrs` of the prefix-edited pass (V⁻) instead of the plain cache
    chunk_guide = spec.get("chunk_guide")
    assert not (chunk_guide and cag), "chunk_guide and cag are exclusive"
    regions = (*REGIONS, *EXTRA_REGIONS)
    for t in terms:
        if "rand" in t:
            t.setdefault("thresh", None)
        for k in ("cum", "topk"):  # model-agnostic selectors (θ does not transfer across models): same machinery
            if k in t:
                assert "thresh" not in t, f"a term has one of thresh / cum / topk: {t}"
                t["thresh"], t["_sel"] = None, k
        assert not ("mask" in t and "thresh" in t), f"a term has mask or thresh, not both: {t}"
        assert any(k in t for k in ("mask", "thresh", "prefix")), f"empty term: {t}"
        for c in t.get("mask", []):
            assert c["region"] in regions and all(0 <= L < N_LAYERS for L in c["layers"]), c
        for c in t.get("prefix", []):
            assert c["rows"] in regions and c["cols"] in regions, c
            assert all(0 <= L < N_LAYERS for L in c.get("layers", [])), c
        t.setdefault("thresh_regions", ["cam1", "cam2", "instr", "textrest"])
    steps = set(spec["steps"]) if "steps" in spec else None
    vscale = float(spec["vscale"]) if "vscale" in spec else None  # control: plain velocity scaling
    keep_only = spec.get("keep_only")  # [{"region", "layers"}]: no guidance, the expert sees only these KV cells
    for c in keep_only or []:
        assert c["region"] in regions and all(0 <= L < N_LAYERS for L in c["layers"]), c
    # "vguide": {"prefix": [...], "gamma": γ, "region": "cam2", "layers": [8..17], "norm": true}: the keep-only base
    # pass reads a cache whose region values on those layers are V⁺ + γ (V⁺ − V⁻) (V⁻ = the alt prefix with the
    # prefix blocks), rescaled per token to ‖V⁺‖ if "norm" (KV-value guidance, one expert pass)
    vguide = spec.get("vguide")
    # "vguide2": a second vguide (own prefix / region / layers / gamma / norm) applied on top of the first, its V⁻ from
    # its own prefix-edited pass (e.g. text values, V⁻ = text → img blocked); "text_src": {"prefix": [...], "region":
    # "text", "layers": [0..17], "attrs": ["keys", "values"]}: with keep_only, those cells of the expert's read come from
    # the prefix-edited pass (e.g. text that never saw the images); the VLM pass the other cells come from is unchanged
    vguide2 = spec.get("vguide2")
    text_src = spec.get("text_src")
    assert (vguide2 is None or vguide is not None) and (text_src is None or keep_only is not None), \
        "vguide2 needs vguide, text_src needs keep_only"
    # "v_proj": {"path": npz (U_name, U_rel, mu), "mode": "T0" | "N" | "R", "U": "U_name" | "U_rel", "k": 4,
    # "layers": [16], "region": "text", "zero_u": false, "norm": false} (with keep_only): affine map of the region values the expert
    # reads on those layers (keys untouched, so the attention weights stay): T0 v' = mu; N v' = v - U U^T (v - mu);
    # R v' = mu + U U^T (v - mu), U = the first k columns ("zero_u": U = 0, smoke)
    v_proj = spec.get("v_proj")
    assert v_proj is None or keep_only is not None, "v_proj needs keep_only"
    if v_proj is not None:
        import numpy as _np

        _z = _np.load(v_proj["path"])
        _mu = torch.from_numpy(_z["mu"]).float()
        _U = torch.zeros(_mu.shape[0], 0) if v_proj["mode"] == "T0" else \
            torch.from_numpy(_z[v_proj["U"]][:, : int(v_proj["k"])]).float()
        if v_proj.get("zero_u"):
            _U = torch.zeros_like(_U)
        _P = _U @ _U.T  # (D, D)
    if vguide is not None and vguide.get("ortho"):
        assert not vguide.get("norm", True), "vguide ortho is used without the norm rescale (set norm false)"
    # "front_topk": {"k": 32, "layers": [8..17], "prefix": [...], "region": "cam1"} (with keep_only): per sample, the
    # k region tokens with the largest mean over those layers of ‖V⁺ − V⁻‖ (V⁻ = the prefix-edited pass) are added
    # to the expert's kept cells on those layers (dual-view spec idea 1; chosen once per sample_actions call)
    front_topk = spec.get("front_topk")
    assert front_topk is None or keep_only is not None, "front_topk needs keep_only"
    # "l7res": {"prefix": [...], "gamma": γ, "layer": 7, "rows": "img", "norm": true}: in-stream residual guidance,
    # see l7res_cache (the keep-only base reads its cache; vguide, if any, edits on top of it)
    l7res = spec.get("l7res")
    # "base_prefix": [{"rows", "cols", "layers", "bias"}]: the keep-only base reads a prefix re-run with these edits
    # (e.g. +Δz on img → instr logits in VLM L3-7: single-pass cross-modal logit gain)
    base_prefix = spec.get("base_prefix")
    # "logit_bias": [{"region", "layers", "beta"}]: + β on the expert's pre-softmax logits of those region columns
    logit_bias = spec.get("logit_bias")
    # "dim_keep": {"keep_only": [...], "dims": [0, 1, 2]}: with keep_only, those action dims are taken from a second
    # pass in which the expert reads only dim_keep's cells (e.g. xyz from agentview + wrist, rotation / gripper from
    # the wrist alone)
    dim_keep = spec.get("dim_keep")
    # "mass_swap": "A" | "B" (with keep_only = both images): attention-mass controls, see mass_swap_mask
    mass_swap = spec.get("mass_swap")
    # "keep_zero": true (with keep_only): the expert's reads of the masked prefix columns are removed WITHOUT
    # renormalising — the softmax runs over every column as usual, then those probabilities are set to 0 (the kept
    # columns keep the mass they had in the full read; each action row's prefix + suffix weights sum to < 1)
    keep_zero = bool(spec.get("keep_zero"))
    # "head_mask": [{"layers": [16], "region": "text", "heads": [h, ...]}] (with keep_only keeping that region on those
    # layers): the region's columns are read only by those query heads at those layers, every other head is masked
    head_mask = spec.get("head_mask")
    assert not (keep_zero and (keep_only is None or mass_swap is not None)), "keep_zero needs keep_only, no mass_swap"
    # "phase": "pre" | "post" (with keep_only): the keep-only mask applies only to batch rows whose episode has not yet /
    # has already issued its first gripper-close command (PHASE_ROWS, set by the policy server); other rows read the
    # full cache
    phase = spec.get("phase")
    assert phase in (None, "pre", "post") and (phase is None or keep_only is not None), phase
    # "kv_record": {"region": "cam1", "path": p, "mode": "mean" | "first"}: save the prefix cache's keys / values on
    # the region (per layer, head, token position, dim): their running mean over every sample, or the first sample
    kv_record = spec.get("kv_record")
    # "kv_replace": {"region": "cam1", "path": p}: every prefix pass's keys / values on the region are replaced by the
    # saved tensors (all layers; attention to the region stays, its content changes)
    kv_replace = spec.get("kv_replace")
    kv_src = torch.load(kv_replace["path"]) if kv_replace else None
    cam1_src = spec.get("cam1_src")
    if cam1_src:
        CAM1_ROWS["mode"], CAM1_ROWS["path"] = cam1_src["mode"], cam1_src.get("path")
    # "attn_log": true: accumulate the action rows' attention mass on each region per expert layer (stats
    # attn_<region>_L<l> / attn_calls = mean over calls of the head / row mean; after any masking)
    attn_log = bool(spec.get("attn_log"))
    # "ground_route": {"layers": [8..15], "lam": λ, "s": [s_lo, s_hi], "cols": ["cam1", "textnb"], "top": 0.1}: VLM
    # grounding-certainty soft routing. In the prefix pass, per sample, the target noun-phrase tokens' attention
    # (head / token mean) on the image patches in those VLM layers gives s = wrist share (wrist / (wrist + agentview))
    # × wrist concentration (mass of the top `top` fraction of the normalised wrist map), averaged over the layers;
    # c = clip((s − s_lo) / (s_hi − s_lo)); the expert's logits on the "cols" regions get −λ · c in every layer
    # (use with keep_only cam1 + cam2 + textnb: <bos> always blocked, c → 1 ≈ wrist only)
    ground = spec.get("ground_route")
    # "cache_edit": callable(cache, st, run_prefix, stats) -> cache (with keep_only; Python callers only, e.g. the
    # spec v3 offline check): the keep-only pass reads the returned cache (built once per sample_actions call)
    cache_edit = spec.get("cache_edit")
    assert cache_edit is None or keep_only is not None, "cache_edit needs keep_only"
    # "dec_vedit": {"prefix": [...], "layers": [8..17], "edits": [{"region": "cam2", "gamma": .75},
    # {"region": "cam1", "a": 1.5, "b": -1.15}]} (with keep_only; spec v3 C1b): the keep-only pass reads values
    # V⁺ + γ (V⁺ − V^dec) or a V⁺ + b V^dec on those regions / layers (V^dec = the prefix-edited pass, e.g. img <-> tc
    # blocked both ways), keys K⁺; same arithmetic as spec_check.py's C1b cache_edit
    dec_vedit = spec.get("dec_vedit")
    assert dec_vedit is None or keep_only is not None, "dec_vedit needs keep_only"
    dims = int(spec.get("dims", 6))
    st: dict[str, Any] = {"k": 0, "mode": None, "off": False, "ebias_flux": {}, "zops": {}, "ezops": {}}
    _ZERO_STATE["st"] = st
    _ZERO_STATE["ecfg"] = expert[0].self_attn.config
    stats: dict[str, float] = defaultdict(float)
    orig_embed, orig_denoise = model.embed_prefix, model.denoise_step
    pwe = model.paligemma_with_expert
    orig_pwe_forward = pwe.forward

    def pwe_forward(*a: Any, **kw: Any) -> Any:
        emb = kw.get("inputs_embeds")
        if not st["off"] and emb is not None and emb[1] is None and kw.get("use_cache"):  # sample_actions prefix pass
            st["prefix_kw"] = dict(kw)
            st["alt"] = {}
            st["ebias_flux"] = {}
            ghs = []
            if ground:
                st["gr_s"] = []
                for Lg in ground.get("layers", list(range(8, 16))):
                    ghs.append(vlm_layers[Lg].self_attn.register_forward_pre_hook(ground_hook, with_kwargs=True))
            try:
                res = orig_pwe_forward(*a, **kw)
            finally:
                for h in ghs:
                    h.remove()
            if ground:
                s_ = torch.stack(st["gr_s"]).mean(0)  # (B,)
                lo, hi = ground["s"]
                c_ = ((s_ - lo) / (hi - lo)).clamp(0, 1)
                cm = torch.zeros_like(st["reg"]["all"])
                for r in ground.get("cols", ["cam1", "textnb"]):
                    cm = cm | st["reg"][r]
                st["ground_bias"] = -float(ground["lam"]) * c_[:, None] * cm.float()
                stats["ground_s"] += float(s_.mean())
                stats["ground_c"] += float(c_.mean())
                stats["ground_calls"] += 1
                if GATE_TRACE is not None:
                    GATE_TRACE.extend(s_.tolist())
            cache = res[1]
            if PREFIX_PROBE is not None:
                Ls = PREFIX_PROBE.get("layers", [16, 17])
                def kv_of(c: Any) -> tuple:
                    return (torch.stack([c.layers[L].keys for L in Ls], 1).float().cpu(),
                            torch.stack([c.layers[L].values for L in Ls], 1).float().cpu())
                PREFIX_PROBE["out"] = {"normal": kv_of(cache)}
                for nm_, pf_ in PREFIX_PROBE["prefixes"].items():
                    PREFIX_PROBE["out"][nm_] = kv_of(run_prefix(pf_))
            if kv_record:
                reg = st["reg"][kv_record.get("region", "cam1")]
                ks = torch.stack([cache.layers[L].keys for L in range(N_LAYERS)], 1)  # (B, L, Hkv, P, D)
                vs = torch.stack([cache.layers[L].values for L in range(N_LAYERS)], 1)
                for i in range(ks.shape[0]):
                    idx = reg[i].nonzero()[:, 0]
                    k_i, v_i = ks[i][..., idx, :].float().cpu(), vs[i][..., idx, :].float().cpu()
                    if kv_record.get("mode", "mean") == "first":
                        if "rec_k" not in st:
                            st["rec_k"], st["rec_v"], st["rec_n"] = k_i, v_i, 1
                    else:
                        if "rec_k" not in st:
                            st["rec_k"], st["rec_v"], st["rec_n"] = torch.zeros_like(k_i), torch.zeros_like(v_i), 0
                        st["rec_k"] += k_i
                        st["rec_v"] += v_i
                        st["rec_n"] += 1
                stats["kv_record_calls"] += 1
                if int(stats["kv_record_calls"]) % 20 == 1:
                    save_record()
            if kv_src is not None:
                reg = st["reg"][kv_replace.get("region", "cam1")]
                for L in range(N_LAYERS):
                    lay = cache.layers[L]
                    for i in range(reg.shape[0]):
                        idx = reg[i].nonzero()[:, 0]
                        assert len(idx) == kv_src["k"].shape[-2], "kv_replace: region size differs from the source"
                        lay.keys[i][..., idx, :] = kv_src["k"][L].to(lay.keys.device, lay.keys.dtype)
                        lay.values[i][..., idx, :] = kv_src["v"][L].to(lay.values.device, lay.values.dtype)
                stats["kv_replace_calls"] += 1
            if cam1_src:
                reg = st["reg"]["cam1"]
                src = CAM1_ROWS.get("src")
                rec = []
                for i in range(reg.shape[0]):
                    idx = reg[i].nonzero()[:, 0]
                    rec.append((torch.stack([cache.layers[L].keys[i][..., idx, :] for L in range(N_LAYERS)]).clone(),
                                torch.stack([cache.layers[L].values[i][..., idx, :] for L in range(N_LAYERS)]).clone()))
                CAM1_ROWS["rec"] = rec
                for i, sv in enumerate(src or []):
                    if sv is None:
                        continue
                    idx = reg[i].nonzero()[:, 0]
                    assert len(idx) == sv[0].shape[-2], "cam1_src: region size differs from the stored one"
                    for L in range(N_LAYERS):
                        cache.layers[L].keys[i][..., idx, :] = sv[0][L]
                        cache.layers[L].values[i][..., idx, :] = sv[1][L]
                    stats["cam1_spliced_rows"] += 1
                stats["cam1_calls"] += 1
            return res
        return orig_pwe_forward(*a, **kw)

    def ground_hook(m: Any, args: tuple, kwargs: dict) -> None:
        """VLM prefix layer pre-hook (ground_route): target-noun rows → image columns attention, s per sample."""
        from transformers.models.gemma.modeling_gemma import apply_rotary_pos_emb

        hs = args[0] if args else kwargs["hidden_states"]
        q = m.q_proj(hs).view(*hs.shape[:-1], -1, m.head_dim).transpose(1, 2)
        k = m.k_proj(hs).view(*hs.shape[:-1], -1, m.head_dim).transpose(1, 2)
        cos, sin = kwargs["position_embeddings"]
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        k = k.repeat_interleave(q.shape[1] // k.shape[1], 1)
        tgt = st["reg"]["target"]  # (B, P)
        out = []
        for i in range(hs.shape[0]):
            rows = tgt[i].nonzero()[:, 0]
            if len(rows) == 0:
                out.append(torch.zeros((), device=hs.device))
                continue
            lg = (q[i][:, rows].float() @ k[i].float().transpose(-1, -2)) * m.scaling
            am = kwargs["attention_mask"]
            if am is not None:
                lg = lg + am[i][:, rows].float()
            pr = lg.softmax(-1).mean((0, 1))  # (P,)
            w, av = pr[st["reg"]["cam2"][i]], pr[st["reg"]["cam1"][i]]
            mw, ma = w.sum(), av.sum()
            share = mw / (mw + ma + 1e-9)
            p = w / (mw + 1e-9)
            kk = max(1, int(round(float(ground.get("top", 0.1)) * p.numel())))
            out.append(share * p.topk(kk).values.sum())
        st["gr_s"].append(torch.stack(out))
        return None

    def save_record() -> None:
        if "rec_k" in st and st["rec_n"]:
            n = st["rec_n"] if kv_record.get("mode", "mean") != "first" else 1
            torch.save({"k": st["rec_k"] / n, "v": st["rec_v"] / n, "n": st["rec_n"],
                        "region": kv_record.get("region", "cam1")}, kv_record["path"])

    if kv_record:
        atexit.register(save_record)

    def run_prefix(prefix: list, fwd: dict[int, Any] | None = None) -> Any:
        """Re-run the sample_actions prefix pass with (rows → cols) edits and return its KV cache. An entry without
        "bias" blocks the reads (−inf), with "bias": z adds z to those pre-softmax logits; "layers" limits it to those
        VLM layers (per-layer self_attn pre-hooks; a block without "layers" goes in the shared mask, a bias without
        "layers" applies in every layer). `fwd` = {layer: forward hook} (e.g. read / rewrite a layer's output)."""
        kw = dict(st["prefix_kw"])
        am = kw["attention_mask"]
        neg = torch.as_tensor(OPENPI_ATTENTION_MASK_VALUE, dtype=am.dtype, device=am.device)
        blk = torch.zeros(am.shape[0], am.shape[-2], am.shape[-1], dtype=torch.bool, device=am.device)
        lops: dict[int, list] = defaultdict(list)
        zops: dict[int, Any] = {}
        for c in prefix:
            b = st["reg"][c["rows"]][:, :, None] & st["reg"][c["cols"]][:, None, :]
            if c.get("zero"):  # remove those reads WITHOUT renormalising: the softmax is taken as usual, then the
                # (row, col) probabilities are set to 0 (the row's other weights keep their values, sum < 1)
                for L in c.get("layers", range(N_LAYERS)):
                    zops[L] = zops[L] | b if L in zops else b
            elif "bias" in c:
                for L in c.get("layers", range(N_LAYERS)):
                    lops[L].append((b, float(c["bias"])))
            elif "layers" in c:
                for L in c["layers"]:
                    lops[L].append((b, None))
            else:
                blk |= b
        kw["attention_mask"] = torch.where(blk[:, None], neg, am)
        hs = []
        for L, ops in lops.items():
            def lhook(m: Any, args: tuple, kwargs: dict, ops: list = ops) -> Any:
                a = kwargs["attention_mask"]
                for b, z in ops:
                    a = torch.where(b[:, None], neg, a) if z is None else a + (b[:, None].to(a.dtype) * z)
                kwargs["attention_mask"] = a
                stats["alt_layer_blocks"] += 1
                return args, kwargs
            hs.append(vlm_layers[L].self_attn.register_forward_pre_hook(lhook, with_kwargs=True))
        for L, f in (fwd or {}).items():
            hs.append(vlm_layers[L].register_forward_hook(f))
        lm_cfg = vlm_layers[0].self_attn.config
        impl = lm_cfg._attn_implementation
        if zops:
            st["zops"] = zops
            lm_cfg._attn_implementation = "sc_zero_reads"
        try:
            with torch.inference_mode():
                _, cache = orig_pwe_forward(**kw)
        finally:
            for h in hs:
                h.remove()
            lm_cfg._attn_implementation = impl
            st["zops"] = {}
        stats["alt_prefix_calls"] += 1
        return cache

    def alt_cache(ti: Any, t: dict) -> Any:
        """Prefix KV cache with the term's (rows → cols) edits; one per sample_actions call."""
        key = "pfx:" + json.dumps(t["prefix"], sort_keys=True)  # same edits → same cache (one VLM pass per pattern)
        if key not in st["alt"]:
            st["alt"][key] = run_prefix(t["prefix"])
        return st["alt"][key]

    def l7res_cache() -> Any:
        """In-stream residual guidance: h⁻ = the "layer" (7) output of a prefix pass with l7res's prefix edits (e.g.
        img → instr blocked in L3-7); a second, unedited pass rewrites that layer's output on the "rows" (img) tokens to
        h⁺ + γ (h⁺ − h⁻) (rescaled per token to ‖h⁺‖ if "norm") and runs the later layers on it; its cache is returned
        (layers ≤ "layer" equal the plain cache)."""
        if "l7" not in st["alt"]:
            g = l7res
            Lr = int(g.get("layer", 7))
            rows = st["reg"][g.get("rows", "img")][..., None]  # (B, P, 1)
            gam = float(g["gamma"])
            cap: dict[str, Any] = {}

            def capf(m: Any, a: tuple, out: Any) -> None:
                cap["h"] = (out[0] if isinstance(out, tuple) else out).detach().clone()

            run_prefix(g["prefix"], {Lr: capf})

            def modf(m: Any, a: tuple, out: Any) -> Any:
                h = out[0] if isinstance(out, tuple) else out
                hp, hn = h.float(), cap["h"].float()
                hh = hp + gam * (hp - hn)
                if g.get("norm", True):
                    hh = hh * hp.norm(dim=-1, keepdim=True) / (hh.norm(dim=-1, keepdim=True) + 1e-6)
                stats["l7res_dh"] += float(((hp - hn).norm(dim=-1) * rows[..., 0]).sum() / rows.sum().clamp(min=1))
                stats["l7res_rel"] += float(((hp - hn).norm(dim=-1) / (hp.norm(dim=-1) + 1e-6) * rows[..., 0]).sum()
                                            / rows.sum().clamp(min=1))
                new = torch.where(rows, hh.to(h.dtype), h)
                return (new, *out[1:]) if isinstance(out, tuple) else new

            st["alt"]["l7"] = run_prefix([], {Lr: modf})
            stats["l7res_builds"] += 1
        return st["alt"]["l7"]

    def vguide_cache(base: Any, rowscale: Any = None, g: Any = None, key: str = "vg") -> Any:
        """The prefix KV with value (and key) guidance on the vguide region / layers; built once per sample_actions
        call. γ_V per layer = "gamma", or with "homeo": {"r", "min", "max"} per sample clip(r / F, min, max), F =
        ‖ΔV_region‖_F / ‖V⁺_region‖_F (relative instruction flux, logged as vg_F_L<l>); "omega": 18 per-layer weights
        multiply γ; γ_K = "alpha_k" · γ_V if given, else "gamma_k" (· omega). "flux": {"eta", "layers_s" (8-15),
        "layers" (8-17), "clip" (2)} adds η · ẑ_i to the expert's logits on region column i in those layers, ẑ = per
        sample z-score (clipped) of the mean over layers_s of ‖ΔV_i‖ / ‖V⁺_i‖."""
        import copy

        if key not in st["alt"] or rowscale is not None:  # rowscale (B,): per-row γ multiplier, rebuilt each call
            g = vguide if g is None else g
            alt = alt_cache(-1, {"prefix": g["prefix"]})
            out = copy.deepcopy(base)
            reg = st["reg"][g.get("region", "cam2")]
            col = reg[:, None, :, None]  # (B, 1, P, 1)
            colf = col.float()
            homeo, omega, ak = g.get("homeo"), g.get("omega"), g.get("alpha_k")
            for L in g.get("layers", list(range(8, 18))):
                wl = float(omega[L]) if omega is not None else 1.0
                vp, vm = out.layers[L].values.float(), alt.layers[L].values.float()
                F = ((vp - vm) * colf).flatten(1).norm(dim=1) / ((vp * colf).flatten(1).norm(dim=1) + 1e-6)  # (B,)
                colL = col
                if (sel := g.get("sel")) is not None:  # "sel": {"frac": q}: only the region tokens whose relative
                    # value change ‖V⁺ − V⁻‖ / ‖V⁺‖ is in the top q of the sample's region (per layer) are guided
                    dn = (vp - vm).norm(dim=-1)  # (B, Hkv, P)
                    rel = (dn / (vp.norm(dim=-1) + 1e-6)).amax(1)  # (B, P)
                    rel = torch.where(reg, rel, torch.full_like(rel, -1.0))
                    kk = (reg.sum(-1).float() * float(sel["frac"])).ceil().clamp(min=1).long()  # (B,)
                    srt = rel.sort(-1, descending=True).values
                    thr = srt.gather(1, (kk - 1)[:, None])  # (B, 1) k-th largest
                    pick = reg & (rel >= thr)
                    colL = pick[:, None, :, None]
                    e_all = (dn.pow(2).sum(1) * reg).sum(-1)
                    e_sel = (dn.pow(2).sum(1) * pick).sum(-1)
                    stats[f"vg_sel_energy_L{L}"] += float((e_sel / e_all.clamp(min=1e-9)).mean())
                    stats["vg_sel_tokens"] += float(pick.sum(-1).float().mean())
                stats[f"vg_F_L{L}"] += float(F.mean())
                stats[f"vg_F2_L{L}"] += float(F.pow(2).mean())
                if homeo is not None:
                    gv: Any = (float(homeo["r"]) / (F + 1e-6)).clamp(float(homeo.get("min", 0.4)),
                                                                     float(homeo.get("max", 2.2)))[:, None, None, None]
                    stats[f"vg_gamma_L{L}"] += float(gv.mean())
                else:
                    gv = float(g["gamma"])
                gv = gv * wl
                if rowscale is not None:
                    gv = gv * rowscale.float().to(vp.device)[:, None, None, None]
                gk = ak * gv if ak is not None else float(g.get("gamma_k", 0.0)) * wl
                for attr, gam in (("values", gv), ("keys", gk)):
                    if isinstance(gam, float) and gam == 0.0:
                        continue
                    xp, xm = getattr(out.layers[L], attr), getattr(alt.layers[L], attr)
                    dx = xp.float() - xm.float()
                    if g.get("ortho"):  # drop the part of Δ parallel to X⁺ (massive-activation axis), no rescale
                        xpf = xp.float()
                        dx = dx - (dx * xpf).sum(-1, keepdim=True) / (xpf.pow(2).sum(-1, keepdim=True) + 1e-6) * xpf
                    xh = xp.float() + gam * dx
                    if g.get("norm", True):
                        xh = xh * xp.float().norm(dim=-1, keepdim=True) / (xh.norm(dim=-1, keepdim=True) + 1e-6)
                    setattr(out.layers[L], attr, torch.where(colL, xh.to(xp.dtype), xp))
                    stats[f"vguide_d{attr[0]}"] += float(((xh - xp.float()).norm(dim=-1) * colL[..., 0]).sum()
                                                         / colL.sum().clamp(min=1))
            if (fx := g.get("flux")) is not None:
                ls = fx.get("layers_s", list(range(8, 16)))
                s_ = 0.0
                for L in ls:
                    vp, vm = base.layers[L].values.float(), alt.layers[L].values.float()  # (B, Hkv, P, D)
                    s_ = s_ + ((vp - vm).norm(dim=-1) / (vp.norm(dim=-1) + 1e-6)).mean(1)  # (B, P)
                s_ = s_ / len(ls)
                m = reg.float()
                n = m.sum(-1, keepdim=True).clamp(min=1)
                mu = (s_ * m).sum(-1, keepdim=True) / n
                sd = (((s_ - mu) * m).pow(2).sum(-1, keepdim=True) / n).sqrt()
                z = ((s_ - mu) / (sd + 1e-6)).clamp(-float(fx.get("clip", 2.0)), float(fx.get("clip", 2.0))) * m
                bias = float(fx["eta"]) * z  # (B, P), zero off the region
                for L in fx.get("layers", list(range(8, 18))):
                    st["ebias_flux"][L] = bias
                stats["flux_zabs"] += float((z.abs() * m).sum() / m.sum().clamp(min=1))
            stats[f"{key}uide_builds"] += 1
            if rowscale is not None:
                return out
            st["alt"][key] = out
        return st["alt"][key]

    def topk_cols(plain: Any) -> Any:
        """(B, P) bool: front_topk's chosen tokens, once per sample_actions call."""
        if "topk" not in st["alt"]:
            g = front_topk
            alt = alt_cache(-2, {"prefix": g["prefix"]})
            reg = st["reg"][g.get("region", "cam1")]
            ls = g.get("layers", list(range(8, 18)))
            sc = 0.0
            for L in ls:
                vp, vm = plain.layers[L].values.float(), alt.layers[L].values.float()  # (B, Hkv, P, D)
                sc = sc + (vp - vm).norm(dim=-1).mean(1) / len(ls)  # (B, P)
            sc = sc.masked_fill(~reg, float("-inf"))
            k = min(int(g["k"]), int(reg.sum(-1).min()))
            idx = sc.topk(k, dim=-1).indices
            st["alt"]["topk"] = torch.zeros_like(reg).scatter_(1, idx, True) & reg
            stats["topk_builds"] += 1
            stats["topk_cells"] += float(st["alt"]["topk"].sum())
        return st["alt"]["topk"]

    def swap_cache(base: Any, alt: Any, cols: dict[int, Any], attrs: tuple = ("keys", "values")) -> Any:
        """Copy of `base` whose (layer, column) cells in `cols` hold `alt`'s `attrs` (keys and / or values)."""
        import copy

        out = copy.deepcopy(base)
        for L, c in cols.items():
            m = c[:, None, :, None]  # (B, 1, P, 1)
            lay, src = out.layers[L], alt.layers[L]
            for at in attrs:
                setattr(lay, at, torch.where(m, getattr(src, at), getattr(lay, at)))
        stats["swapped_cells"] += float(sum(c.any(-1).float().sum() for c in cols.values()))
        return out

    def embed_wrapped(images: Any, img_masks: Any, tokens: Any, masks: Any, *a: Any, **kw: Any) -> Any:
        out = orig_embed(images, img_masks, tokens, masks, *a, **kw)
        if st["off"]:
            return out
        pad = out[1]
        st["reg"] = {r: m & pad.bool() for r, m in region_masks(tk, tokens, masks, pad).items()}
        st["reg"]["all"] = pad.bool()
        txt = st["reg"]["text"]  # first text column = <bos> (attention-sink candidate, no instruction content)
        first = txt.float().argmax(-1)
        st["reg"]["bos"] = torch.zeros_like(txt).scatter_(1, first[:, None], True) & txt.any(-1, keepdim=True)
        st["reg"]["textnb"] = txt & ~st["reg"]["bos"]  # every text column but <bos>
        last = txt.shape[1] - 1 - txt.flip(-1).float().argmax(-1)  # last text column (the closing newline)
        st["reg"]["sink"] = (st["reg"]["bos"] | torch.zeros_like(txt).scatter_(1, last[:, None], True)) & txt.any(
            -1, keepdim=True)
        st["reg"]["tc"] = txt & ~st["reg"]["sink"]
        st["reg"]["name"] = name_mask(tk, tokens.cpu(), masks.cpu(), pad.shape[1]).to(pad.device) & pad.bool()
        st["reg"]["target"] = name_mask(tk, tokens.cpu(), masks.cpu(), pad.shape[1], first_only=True).to(
            pad.device) & pad.bool()
        stats["target_found"] += float(st["reg"]["target"].any(-1).sum())
        st["reg"]["textnotgt"] = st["reg"]["text"] & ~st["reg"]["target"]  # every text column but the target name
        st["reg"]["rel"] = rel_mask(tk, tokens.cpu(), masks.cpu(), pad.shape[1]).to(pad.device) & pad.bool()
        st["reg"]["content"] = content_mask(st["reg"]["instr"], tk, tokens.cpu(), masks.cpu(),
                                            pad.shape[1]).to(pad.device) & pad.bool()
        stats["name_found"] += float(st["reg"]["name"].any(-1).sum())
        st["P"] = pad.shape[1]
        st["k"] = 0
        stats["prefix_calls"] += 1
        return out

    def mass_of(attn: Any, hs: Any, kwargs: dict, L: int, full: bool = False) -> Any:
        """(B, P) attention mass of the action rows on each prefix column (mean over heads and rows)."""
        from transformers.models.gemma.modeling_gemma import apply_rotary_pos_emb

        q = attn.q_proj(hs).view(*hs.shape[:-1], -1, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(hs).view(*hs.shape[:-1], -1, attn.head_dim).transpose(1, 2)
        cos, sin = kwargs["position_embeddings"]
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        kp = st["cache"].layers[L].keys
        keys = torch.cat([kp, k], 2).float()
        keys = keys.repeat_interleave(q.shape[1] // keys.shape[1], 1)
        logits = (q.float() @ keys.transpose(-1, -2)) * attn.scaling + kwargs["attention_mask"].float()
        # last chunk_size rows = action tokens (π0.5: the whole suffix; π0: drops the leading state token)
        probs = logits.softmax(-1)[..., -model.config.chunk_size :, : st["P"]]  # (B, H, rows, P)
        if st.get("need_probs"):
            st["probs"][L] = probs
        if full:
            return probs
        return probs.mean((1, 2))

    def mass_swap_mask(attn: Any, hs: Any, kwargs: dict, L: int, am: Any) -> Any:
        """Per (sample, head, row) additive biases on the keep-only mask (both images kept, text masked) that move
        attention mass between regions while keeping each region's internal distribution:
        "A" (wrist content, image mass): agentview masked, wrist logits + log((Z_w + Z_a) / Z_w) — the wrist gets the
        whole image mass ko_img gives both images; "B" (image content, wrist mass): both images + log(Z_w / (Z_w + Z_a))
        — the images together get the mass ko_wall gives the wrist. Suffix logits untouched. "W" (keep_only wrist +
        text): text and suffix logits + ls − logaddexp(lt, ls) (lt / ls = logsumexp of the text / suffix logits), so
        the wrist mass is e^lw / (e^lw + e^ls) = the wrist-only (ko_wall) mass with the wrist's own distribution, and
        text takes its share from the suffix at ko_cam1's text : suffix ratio (text masked → bias 0)."""
        from transformers.models.gemma.modeling_gemma import apply_rotary_pos_emb

        q = attn.q_proj(hs).view(*hs.shape[:-1], -1, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(hs).view(*hs.shape[:-1], -1, attn.head_dim).transpose(1, 2)
        cos, sin = kwargs["position_embeddings"]
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        keys = torch.cat([st["cache"].layers[L].keys, k], 2).float()
        keys = keys.repeat_interleave(q.shape[1] // keys.shape[1], 1)
        logits = (q.float() @ keys.transpose(-1, -2)) * attn.scaling + am.float()  # (B, H, S, P + S)
        P = st["P"]
        neg = torch.finfo(torch.float32).min
        w, a = st["reg"]["cam2"][:, None, None, :], st["reg"]["cam1"][:, None, None, :]
        lw = logits[..., :P].masked_fill(~w, neg).logsumexp(-1)  # (B, H, S)
        la = logits[..., :P].masked_fill(~a, neg).logsumexp(-1)
        lwa = torch.logaddexp(lw, la)
        H, S = logits.shape[1], logits.shape[2]
        out = am.float().expand(am.shape[0], H, S, am.shape[-1]).clone()
        if mass_swap == "W":
            tx = st["reg"]["text"][:, None, None, :]
            lt = logits[..., :P].masked_fill(~tx, neg).logsumexp(-1)
            ls = logits[..., P:].logsumexp(-1)
            b = (ls - torch.logaddexp(lt, ls))[..., None]  # (B, H, S, 1), ≤ 0
            out[..., :P] = out[..., :P] + tx.float() * b
            out[..., P:] = out[..., P:] + b
            stats["wmass_bias"] += float(b.mean())
            return out.to(am.dtype)
        pre = out[..., :P]
        if mass_swap == "A":
            pre = torch.where(a, torch.full_like(pre, float(OPENPI_ATTENTION_MASK_VALUE)), pre)
            pre = pre + w.float() * (lwa - lw)[..., None]
        else:
            pre = pre + (w | a).float() * (lw - lwa)[..., None]
        out[..., :P] = pre
        stats["mass_swap_bias"] += float((lwa - lw).mean())
        return out.to(am.dtype)

    def expert_bias(L: int) -> Any:
        eb = st["ebias_flux"].get(L)
        if ground and st.get("ground_bias") is not None:
            eb = st["ground_bias"] if eb is None else eb + st["ground_bias"]
        for c in logit_bias or []:
            if L in c["layers"]:
                b = st["reg"][c["region"]].float() * float(c["beta"])
                eb = b if eb is None else eb + b
        return eb

    def log_attn(m: Any, args: tuple, kwargs: dict, L: int) -> None:
        hs = args[0] if args else kwargs["hidden_states"]
        if ATTN_REC is not None and L in ATTN_REC["layers"]:
            pr = mass_of(m, hs, kwargs, L, full=True)  # (B, H, rows, P)
            tx = st["reg"]["text"]
            ATTN_REC["out"].append({"L": L, "k": st["k"] - 1,
                                    "probs": [pr[i][..., tx[i]].float().cpu() for i in range(pr.shape[0])]})
            mass = pr.mean((1, 2))
        else:
            mass = mass_of(m, hs, kwargs, L)  # (B, P), after this layer's mask
        rg = st["reg"]
        parts = {"cam1": rg["cam1"], "cam2": rg["cam2"], "instr": rg["instr"], "bos": rg["bos"], "state": rg["state"],
                 "othertext": rg["text"] & ~rg["instr"] & ~rg["bos"] & ~rg["state"]}  # disjoint prefix regions
        parts.update({"sink": rg["sink"], "tc": rg["tc"]})  # overlapping: <bos> + last text token / the rest
        for r, mk in parts.items():
            stats[f"attn_{r}_L{L}"] += float((mass * mk.float()).sum(-1).mean())
        if L == 0:
            stats["attn_calls"] += 1

    def pre_hook(L: int) -> Any:
        def hook(m: Any, args: tuple, kwargs: dict) -> Any:
            if st["mode"] == "record":
                hs = args[0] if args else kwargs["hidden_states"]
                st["mass"][L] = mass_of(m, hs, kwargs, L)
                return None
            cols = st.get("cols", {}).get(L) if st["mode"] == "mask" else None
            if cols is not None and phase is not None and PHASE_ROWS["grasped"] is not None:
                g = torch.zeros(cols.shape[0], dtype=torch.bool, device=cols.device)
                gr = torch.as_tensor(PHASE_ROWS["grasped"], dtype=torch.bool, device=cols.device)
                g[: len(gr)] = gr
                on = g if phase == "post" else ~g
                cols = cols & on[:, None]
                if L == 0:
                    stats["phase_rows_on"] += float(on.float().mean())
            if cols is None:
                if keep_zero:  # the expert layers share one config: never leave a stale "sc_zero_reads" on
                    m.config._attn_implementation = "eager"
                if attn_log:
                    log_attn(m, args, kwargs, L)
                return None
            am = kwargs["attention_mask"].clone()
            P = st["P"]
            if keep_zero:  # denoise_step resets the expert to "eager" each call; switch it here, per layer
                z = torch.zeros(am.shape[0], 1, am.shape[-1], dtype=torch.bool, device=am.device)
                z[:, 0, :P] = cols
                st["ezops"][L] = z
                m.config._attn_implementation = "sc_zero_reads"
                stats["keep_zero_layers"] += 1
            else:
                neg = torch.as_tensor(OPENPI_ATTENTION_MASK_VALUE, dtype=am.dtype, device=am.device)
                am[..., :P] = torch.where(cols[:, None, None, :], neg, am[..., :P])
            eb = expert_bias(L)
            if eb is not None:  # additive logit biases (flux / logit_bias) on prefix columns
                am = am.float()
                am[..., :P] = am[..., :P] + eb[:, None, None, :]
                am = am.to(kwargs["attention_mask"].dtype)
            if mass_swap is not None:
                am = mass_swap_mask(m, args[0] if args else kwargs["hidden_states"], kwargs, L, am)
            for hm in head_mask or []:  # per-head reads: the region's columns stay open only on hm["heads"]
                if L in hm["layers"]:
                    H = m.config.num_attention_heads
                    if am.shape[1] != H:
                        am = am.expand(am.shape[0], H, *am.shape[2:]).clone()
                    off = torch.ones(H, dtype=torch.bool, device=am.device)
                    off[list(hm["heads"])] = False
                    blk = off[None, :, None, None] & st["reg"][hm.get("region", "text")][:, None, None, :]
                    neg = torch.as_tensor(OPENPI_ATTENTION_MASK_VALUE, dtype=am.dtype, device=am.device)
                    am[..., :P] = torch.where(blk, neg, am[..., :P])
                    stats["head_mask_layers"] += 1
            kwargs["attention_mask"] = am
            if attn_log:
                log_attn(m, args, kwargs, L)
            return args, kwargs

        return hook

    def fixed_cols(t: dict) -> dict[int, Any]:
        out: dict[int, Any] = {}
        for c in t["mask"]:
            for L in c["layers"]:
                out[L] = out[L] | st["reg"][c["region"]] if L in out else st["reg"][c["region"]].clone()
        return out

    def thresh_cols(t: dict, past_key_values: Any) -> dict[int, Any]:
        regs = t["thresh_regions"]
        E = []  # (B, L, R)
        for L in range(N_LAYERS):
            vals = past_key_values.layers[L].values.float()  # (B, Hkv, P, D)
            row = []
            if t.get("measure") == "read":  # ‖Σ_{j∈R} a_j v_j‖ per head and action row (before o_proj), mean
                pr = st["probs"][L].float()  # (B, H, S, P)
                vv = vals.repeat_interleave(pr.shape[1] // vals.shape[1], 1)  # (B, H, P, D)
                for r in regs:
                    col = st["reg"][r].float()[:, None, None, :]
                    row.append(((pr * col) @ vv).norm(dim=-1).mean((1, 2)))
            else:  # eattn: mass × mean ‖v‖
                vnorm = vals.norm(dim=-1).mean(1)  # (B, P)
                for r in regs:
                    col = st["reg"][r].float()
                    n = col.sum(-1).clamp(min=1)
                    row.append((st["mass"][L] * col).sum(-1) * (vnorm * col).sum(-1) / n)
            E.append(torch.stack(row, -1))
        E = torch.stack(E, 1)
        share = E / E.sum((1, 2), keepdim=True).clamp(min=1e-12)
        if "rand" in t:  # control: `rand` uniformly random cells (same machinery, influence ignored)
            if "gen" not in st:
                st["gen"] = torch.Generator(device=share.device).manual_seed(int(t.get("seed", 0)))
            flat = share.flatten(1)
            idx = torch.rand(flat.shape, generator=st["gen"], device=flat.device).argsort(1)[:, : int(t["rand"])]
            sel = torch.zeros_like(flat, dtype=torch.bool).scatter_(1, idx, True).view_as(share)
        elif t.get("_sel") == "topk":  # the k largest cells
            flat = share.flatten(1)
            sel = torch.zeros_like(flat, dtype=torch.bool).scatter_(1, flat.topk(int(t["topk"]), 1).indices, True)
            sel = sel.view_as(share)
        elif t.get("_sel") == "cum":  # largest cells first until their shares sum to ≥ X (the crossing cell included)
            flat = share.flatten(1)
            srt, idx = flat.sort(1, descending=True)
            keep = (srt.cumsum(1) - srt) < float(t["cum"])
            sel = torch.zeros_like(keep).scatter_(1, idx, keep).view_as(share)
        else:
            sel = share < t["thresh"] if t.get("below") else share >= t["thresh"]  # (B, L, R)
        out: dict[int, Any] = {}
        for L in range(N_LAYERS):
            c = torch.zeros_like(st["reg"][regs[0]])
            for ri, r in enumerate(regs):
                c = c | (sel[:, L, ri][:, None] & st["reg"][r])
                stats[f"sel_{r}_L{L}"] += float(sel[:, L, ri].float().sum())
                stats[f"share_{r}_L{L}"] += float(share[:, L, ri].sum())  # / thresh_samples = mean share
            if t.get("keep"):  # keep-only: mask every other prefix column at this layer (all of it if none chosen)
                c = st["reg"]["all"] & ~c
            if bool(c.any()):
                out[L] = c
        stats["thresh_samples"] += sel.shape[0]
        stats["thresh_share_max"] += float(share.amax((1, 2)).sum())  # / thresh_samples = mean top-cell share
        stats["thresh_cells"] += float(sel.float().sum())
        return out

    def term_on(t: dict, k: int) -> bool:
        s = t.get("steps", steps)
        return s is None or k in s

    pkv_pos = list(inspect.signature(orig_denoise).parameters).index("past_key_values")

    def denoise_wrapped(*a: Any, **kw: Any) -> Any:
        """π0.5 denoise_step(prefix_pad_masks, past_key_values, x_t, timestep) and π0's (state, prefix_pad_masks,
        past_key_values, x_t, timestep): only past_key_values is read / swapped."""
        if st["off"]:
            return orig_denoise(*a, **kw)
        past_key_values = kw["past_key_values"] if "past_key_values" in kw else a[pkv_pos]
        if attn_log:
            st["cache"] = past_key_values

        def call(cache: Any) -> Any:
            if "past_key_values" in kw:
                return orig_denoise(*a, **{**kw, "past_key_values": cache})
            aa = list(a)
            aa[pkv_pos] = cache
            return orig_denoise(*aa, **kw)

        k = st["k"]
        if keep_only is not None and (steps is None or k in steps):  # single pass, expert reads only these cells
            st["k"] += 1
            kept = fixed_cols({"mask": keep_only})
            allc = st["reg"]["all"]
            if front_topk is not None and int(front_topk["k"]) > 0:
                tk_cols = topk_cols(past_key_values)
                for L in front_topk.get("layers", list(range(8, 18))):
                    kept[L] = kept[L] | tk_cols if L in kept else tk_cols
            ko_cols = {L: allc & ~kept[L] if L in kept else allc for L in range(N_LAYERS)}
            st["cols"] = ko_cols
            st["mode"] = "mask"
            st["cache"] = past_key_values
            vg_on = vguide is not None and ("steps" not in vguide or k in vguide["steps"])  # vguide "steps": only
            # those denoising steps read the guided cache, the rest the plain one
            base_cache = (l7res_cache() if l7res is not None else
                          alt_cache("base", {"prefix": base_prefix}) if base_prefix is not None else past_key_values)
            if vg_on and (vguide.get("cgate") is not None or vguide.get("opengrip")):
                # per-row γ: "opengrip" = γ only on rows whose last executed gripper command was open (else plain
                # keep-only); "cgate": [d_lo, d_hi] = γ · clip((d − d_lo) / (d_hi − d_lo)), d = 1 − cos(v⁺, v⁻) over
                # the chunk's first `dims` dims, v⁺ = the plain keep-only pass, v⁻ = the same pass reading the vguide
                # region / layers' values from the prefix-edited pass (2 extra expert passes)
                B = st["reg"]["all"].shape[0]
                rs = torch.ones(B, device=st["reg"]["all"].device)
                v_plain = None
                if vguide.get("opengrip"):
                    go = PHASE_ROWS.get("gripopen")
                    o = torch.ones(B, dtype=torch.bool, device=rs.device)
                    if go is not None:
                        o[: len(go)] = torch.as_tensor(go, dtype=torch.bool, device=rs.device)
                    rs = rs * o.float()
                if vguide.get("cgate") is not None:
                    lo, hi = vguide["cgate"]
                    v_plain = call(base_cache)
                    cells = fixed_cols({"mask": [{"region": vguide.get("region", "cam2"),
                                                  "layers": vguide.get("layers", list(range(8, 18)))}]})
                    v_m = call(swap_cache(base_cache, alt_cache(-1, {"prefix": vguide["prefix"]}), cells, ("values",)))
                    a_, b_ = v_plain[..., :dims].float().flatten(1), v_m[..., :dims].float().flatten(1)
                    dct = 1 - torch.nn.functional.cosine_similarity(a_, b_, dim=-1)
                    rs = rs * ((dct - lo) / (hi - lo)).clamp(0, 1)
                    stats["cgate_d"] += float(dct.mean())
                    stats["cgate_d2"] += float(dct.pow(2).mean())
                    if GATE_TRACE is not None:
                        GATE_TRACE.extend(dct.tolist())
                stats["vg_rowscale"] += float(rs.mean())
                stats["vg_rowscale_n"] += 1
                if v_plain is not None and float(rs.abs().max()) == 0.0:
                    vg_on, base_cache = False, None
                else:
                    base_cache = vguide_cache(base_cache, rowscale=rs)
                if base_cache is None:
                    v = v_plain
            elif vg_on:
                base_cache = vguide_cache(base_cache)
            if vg_on and vguide2 is not None and base_cache is not None:
                base_cache = vguide_cache(base_cache, g=vguide2, key="vg2")
            if text_src is not None and base_cache is not None:
                tkey = f"tsrc{int(vg_on)}"
                if tkey not in st["alt"]:
                    st["alt"][tkey] = swap_cache(
                        base_cache, alt_cache(-4, {"prefix": text_src["prefix"]}),
                        fixed_cols({"mask": [{"region": text_src.get("region", "text"),
                                              "layers": text_src.get("layers", list(range(N_LAYERS)))}]}),
                        tuple(text_src.get("attrs", ("keys", "values"))))
                base_cache = st["alt"][tkey]
            if v_proj is not None and base_cache is not None:
                vkey = f"vproj{int(vg_on)}"
                if vkey not in st["alt"]:
                    import copy

                    out = copy.deepcopy(base_cache)
                    col = st["reg"][v_proj.get("region", "text")][:, None, :, None]  # (B, 1, P, 1)
                    for L in v_proj.get("layers", [16]):
                        v0 = out.layers[L].values
                        vf = v0.float()
                        mu, P_ = _mu.to(vf.device), _P.to(vf.device)
                        if v_proj["mode"] == "T0":
                            vn = mu.expand_as(vf)
                        elif v_proj["mode"] == "N":
                            vn = vf - (vf - mu) @ P_
                        else:
                            vn = mu + (vf - mu) @ P_
                        if v_proj.get("norm"):  # per token ‖v'‖ = ‖v‖ (magnitude kept, direction mapped)
                            vn = vn * vf.norm(dim=-1, keepdim=True) / (vn.norm(dim=-1, keepdim=True) + 1e-6)
                        out.layers[L].values = torch.where(col, vn.to(v0.dtype), v0)
                        dv = ((vn - vf).norm(dim=-1) * col[..., 0]).sum() / col.sum().clamp(min=1)
                        stats[f"vproj_dv_L{L}"] += float(dv)
                        stats[f"vproj_v_L{L}"] += float((vf.norm(dim=-1) * col[..., 0]).sum() / col.sum().clamp(min=1))
                    stats["vproj_builds"] += 1
                    st["alt"][vkey] = out
                base_cache = st["alt"][vkey]
            if dec_vedit is not None and base_cache is not None:
                dkey = f"dve{int(vg_on)}"
                if dkey not in st["alt"]:
                    import copy

                    dec = alt_cache(-5, {"prefix": dec_vedit["prefix"]})
                    out = copy.deepcopy(base_cache)
                    for L in dec_vedit.get("layers", list(range(8, 18))):
                        lay = out.layers[L]
                        vp, vd = lay.values.float(), dec.layers[L].values.float()
                        v = vp.clone()
                        for e in dec_vedit["edits"]:
                            c = st["reg"][e["region"]][:, None, :, None]
                            nv = vp + float(e["gamma"]) * (vp - vd) if "gamma" in e else \
                                float(e["a"]) * vp + float(e["b"]) * vd
                            v = torch.where(c, nv, v)
                        lay.values = v.to(lay.values.dtype)
                    stats["dec_vedit_builds"] += 1
                    st["alt"][dkey] = out
                base_cache = st["alt"][dkey]
            if cache_edit is not None and base_cache is not None:  # offline only: a Python callable
                ckey = f"ce{int(vg_on)}"
                if ckey not in st["alt"]:
                    st["alt"][ckey] = cache_edit(base_cache, st, run_prefix, stats)
                base_cache = st["alt"][ckey]
            if st.get("chunk_neg"):  # chunk_guide's negative sample: region cells read the edited pass
                if "cgneg" not in st["alt"]:
                    cg = chunk_guide
                    st["alt"]["cgneg"] = swap_cache(
                        base_cache, alt_cache(-3, {"prefix": cg["prefix"]}),
                        fixed_cols({"mask": [{"region": cg.get("region", "cam2"),
                                              "layers": cg.get("layers", list(range(8, 18)))}]}),
                        tuple(cg.get("attrs", ("values",))))
                base_cache = st["alt"]["cgneg"]
            if base_cache is not None:
                v = call(base_cache)
            stats["keep_only_steps"] += 1
            if dim_keep is not None:  # these action dims come from a second pass that reads only dim_keep's cells
                dk = fixed_cols({"mask": dim_keep["keep_only"]})
                st["cols"] = {L: allc & ~dk[L] if L in dk else allc for L in range(N_LAYERS)}
                va = call(base_cache)
                v = v.clone()
                idx = list(dim_keep["dims"])
                v[..., idx] = va[..., idx]
                st["cols"] = ko_cols
                stats["dim_keep_steps"] += 1
            ko_terms = [(ti, t) for ti, t in enumerate(terms) if term_on(t, k)]
            if not ko_terms:
                st["mode"] = None
                st.pop("cols", None)
                return v
            # keep-only base + guidance: each term's pass keeps the same keep-only mask (plus its own "mask" cells)
            # and reads its alt prefix KV if it has "prefix" (e.g. wrist rows blocked from cam1 / text in the VLM).
            # "ref": "full" = the term's difference is taken on the full-KV expert instead (v_full − v_i, no keep-only
            # mask); a term "keep_only" list = its own reference mask (v_ref, v_i both read only those cells, e.g.
            # ko_img), the difference added to the keep-only v. "ortho": drop the part of Δ parallel to v (per action
            # row) and keep ‖v‖; "gate": [c_min, c_max] scales w by clip((c − c_min) / (c_max − c_min)), c = 1 − cos
            # of v_ref and v_i xyz over the first "gate_rows" (5) action rows.
            out = v.clone()
            refs: dict[str, Any] = {}
            for ti, t in ko_terms:
                extra = fixed_cols(t) if "mask" in t else {}
                if t.get("ref") == "full" or "keep_only" in t:
                    if "keep_only" in t:
                        kk = fixed_cols({"mask": t["keep_only"]})
                        tcols = {L: allc & ~kk[L] if L in kk else allc for L in range(N_LAYERS)}
                    else:
                        tcols = {}
                    key = json.dumps(t.get("keep_only"))
                    if key not in refs:
                        st["mode"], st["cols"] = ("mask", tcols) if tcols else (None, {})
                        refs[key] = call(past_key_values)
                        st["mode"] = "mask"
                    st["cols"] = {L: tcols.get(L, torch.zeros_like(allc)) | extra.get(L, torch.zeros_like(allc))
                                  for L in range(N_LAYERS)}
                    ref = refs[key]
                else:
                    st["cols"] = {L: ko_cols[L] | extra[L] if L in extra else ko_cols[L] for L in range(N_LAYERS)}
                    ref = v
                if "prefix" in t and "swap" in t:  # only the "swap" cells read the alt prefix KV (e.g. wrist L8-17:
                    # the velocity-space twin of vguide), every other cell keeps the base KV
                    vi = call(swap_cache(past_key_values, alt_cache(ti, t), fixed_cols({"mask": t["swap"]}),
                                         tuple(t.get("swap_attrs", ("keys", "values")))))  # "swap_attrs": ["values"]
                    # = the contrast branch keeps K⁺ and reads V⁻ only
                else:
                    vi = call(alt_cache(ti, t) if "prefix" in t else past_key_values)
                d = (ref[..., :dims] - vi[..., :dims]).float()
                w = torch.full(d.shape[:1], float(t["w"]), device=d.device)
                if "gate" in t:
                    lo, hi = t["gate"]
                    m = int(t.get("gate_rows", 5))
                    gd = int(t.get("gate_dims", 3))  # 3 = xyz (default), 6 = every guided motion dim
                    a, b = ref[:, :m, :gd].float().flatten(1), vi[:, :m, :gd].float().flatten(1)
                    c = 1 - torch.nn.functional.cosine_similarity(a, b, dim=-1)
                    w = w * ((c - lo) / (hi - lo)).clamp(0, 1)
                    stats["gate_c"] += float(c.mean())
                    if GATE_TRACE is not None:
                        GATE_TRACE.extend(c.tolist())
                    stats["gate_on"] += float((w > 0).float().mean())
                vb = out[..., :dims].float()
                if t.get("ortho"):
                    vn = v[..., :dims].float()
                    d = d - (d * vn).sum(-1, keepdim=True) / (vn.pow(2).sum(-1, keepdim=True) + 1e-8) * vn
                    u = vb + w[:, None, None] * d
                    u = u * vn.norm(dim=-1, keepdim=True) / (u.norm(dim=-1, keepdim=True) + 1e-8)
                else:
                    u = vb + w[:, None, None] * d
                if "cap" in t:  # speed cap: per action row, ‖u‖ ≤ cap · ‖v_ref‖ on the guided dims (direction kept)
                    rn = ref[..., :dims].float().norm(dim=-1, keepdim=True)
                    sc = (float(t["cap"]) * rn / (u.norm(dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)
                    stats["cap_on"] += float((sc < 1).float().mean())
                    u = u * sc
                out[..., :dims] = u.to(out.dtype)
                stats["guided_terms"] += 1
                stats["dv_norm"] += float(d.norm(dim=-1).mean())
            st["mode"] = None
            st.pop("cols", None)
            stats["guided_steps"] += 1
            return out
        if vscale is not None and (steps is None or k in steps):  # control: v × s on the motion dims, one pass
            st["k"] += 1
            v = call(past_key_values).clone()
            v[..., :dims] = v[..., :dims] * vscale
            stats["vscale_steps"] += 1
            return v
        active = [(ti, t) for ti, t in enumerate(terms) if term_on(t, k)]
        st["k"] += 1
        if not active:
            st["mode"] = None
            return call(past_key_values)
        st["cache"] = past_key_values
        st["mode"] = "record" if any("thresh" in t for _, t in active) else None
        st["mass"], st["probs"] = {}, {}
        st["need_probs"] = any(t.get("measure") == "read" for _, t in active)
        v = call(past_key_values)
        out = v.clone()
        for ti, t in active:
            st["cols"] = (fixed_cols(t) if "mask" in t else
                          thresh_cols(t, past_key_values) if "thresh" in t else {})
            st["mode"] = "mask"
            if t.get("swap_cells"):  # chosen cells read from the term's alt prefix (no masking): cell-local contrast
                cache = swap_cache(past_key_values, alt_cache(ti, t), st["cols"])
                st["cols"] = {}
            else:
                cache = alt_cache(ti, t) if "prefix" in t else past_key_values
            vi = call(cache)
            out[..., :dims] = out[..., :dims] + t["w"] * (v[..., :dims] - vi[..., :dims])
            stats["guided_terms"] += 1
            stats["dv_norm"] += float((v[..., :dims] - vi[..., :dims]).norm(dim=-1).mean())
        st["mode"] = None
        st.pop("cols", None)
        st.pop("cache", None)
        stats["guided_steps"] += 1
        return out

    orig_sample = model.sample_actions

    def sample_cag(images: Any, img_masks: Any, tokens: Any, masks: Any, *rest: Any, noise: Any = None,
                   num_steps: Any = None, **kw: Any) -> Any:
        """CAG: a = a_u + ω (a_c − a_u), a_u sampled from the same noise with the whole prompt masked out.
        rest = (states, state_masks) for π0.5, (state,) for π0."""
        if noise is None:
            cfg = model.config
            noise = model.sample_noise((tokens.shape[0], cfg.chunk_size, cfg.max_action_dim), tokens.device)
        a_c = orig_sample(images, img_masks, tokens, masks, *rest, noise=noise, num_steps=num_steps, **kw)
        st["off"] = True
        try:
            a_u = orig_sample(images, img_masks, torch.zeros_like(tokens), torch.zeros_like(masks), *rest,
                              noise=noise, num_steps=num_steps, **kw)
        finally:
            st["off"] = False
        stats["cag_calls"] += 1
        return a_u + float(cag["omega"]) * (a_c - a_u)

    def sample_chunk_guide(images: Any, img_masks: Any, tokens: Any, masks: Any, *rest: Any, noise: Any = None,
                           num_steps: Any = None, **kw: Any) -> Any:
        """chunk_guide: a = a⁺ + w (a⁺ − a⁻) on the first dims, a⁺ / a⁻ two full samples from the same noise."""
        if noise is None:
            cfg = model.config
            noise = model.sample_noise((tokens.shape[0], cfg.chunk_size, cfg.max_action_dim), tokens.device)
        a_p = orig_sample(images, img_masks, tokens, masks, *rest, noise=noise, num_steps=num_steps, **kw)
        st["chunk_neg"] = True
        try:
            a_n = orig_sample(images, img_masks, tokens, masks, *rest, noise=noise, num_steps=num_steps, **kw)
        finally:
            st["chunk_neg"] = False
        d = int(chunk_guide.get("dims", 6))
        out = a_p.clone()
        out[..., :d] = a_p[..., :d] + float(chunk_guide["w"]) * (a_p[..., :d] - a_n[..., :d])
        stats["chunk_guide_calls"] += 1
        stats["chunk_guide_da"] += float((a_p[..., :d] - a_n[..., :d]).float().norm(dim=-1).mean())
        return out

    handles = [expert[L].self_attn.register_forward_pre_hook(pre_hook(L), with_kwargs=True) for L in range(N_LAYERS)]
    model.embed_prefix = embed_wrapped
    model.denoise_step = denoise_wrapped
    pwe.forward = pwe_forward
    if cag:
        model.sample_actions = sample_cag
    if chunk_guide:
        assert keep_only is not None, "chunk_guide is implemented on the keep_only path"
        model.sample_actions = sample_chunk_guide

    def detach() -> None:
        for h in handles:
            h.remove()
        del model.embed_prefix, model.denoise_step, pwe.forward
        if cag or chunk_guide:
            del model.sample_actions

    policy._guide_detach = detach
    return {"stats": stats, "spec": spec}


def guide_from_env(policy: Any, raw: str) -> dict[str, Any]:
    spec = json.loads(Path(raw).read_text() if os.path.isfile(raw) else raw)
    if "contrastflow" in spec or "writeback" in spec:  # re-implemented baselines (baseline_hooks.py)
        from baseline_hooks import attach_baseline

        info = attach_baseline(policy, spec)
    else:
        info = attach_guide(policy, spec)
    if log := os.environ.get("SC_GUIDE_LOG"):
        atexit.register(lambda: Path(log).write_text(json.dumps({"spec": spec, "stats": dict(info["stats"])},
                                                                indent=1)))
    return {"guide": spec}
