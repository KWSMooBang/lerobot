"""Closed-loop activation patching between two instructions of equal token length (phase 6, T056).

At every policy call the prefix is run twice: once with a *source* instruction (the target tokens with some words
swapped, e.g. " stove" -> " plate"; same images and state) and once with the real (*target*) instruction, where
chosen activations are replaced by the source run's:
- resid: the residual stream entering VLM layer L (0 = embeddings) at a token region;
- kv: the prefix keys/values that action-expert layers read (the VLM cache of those layers) at a token region
  ("part": "k" or "v" = keys or values only). Value-subspace options (T058): "record": <npz path> accumulates, per
  layer, the second moment of the value difference Δv = v_src − v_tgt over the region positions (written at exit);
  "apply": false records without patching; "proj": <npz with U{L} (d × k_max)>, "k": k patches values with only
  the projection of Δv on the first k columns (v_tgt + Δv U Uᵀ); "proj_random": seed uses a random orthonormal
  k-dim basis instead. "rotate": seed (T080, values) patches v_tgt + c·(v_src − v_tgt) Q with a fixed random
  rotation Q of the head space per layer: the same per-token size of change, in a random direction.
- mlp: the output of VLM MLP L at a token region, either whole ("mode": "out", T056) or only the N
  transcoder features whose source-target activation difference, summed over the region, is largest
  ("mode": "feat", "top": N; "pick": "random" = N random features among those that differ, seeded per call).
  y += sum_f (a_src[f] - a_tgt[f]) W_dec[f] over the chosen f; the transcoder error and the other features keep
  their target values (T057).
- attn (T056): the output of VLM self-attention L (after o_proj, what is added to the residual) at a
  token region.
Source prompt (T072): instead of "swap" (single-token word swaps, equal length), "source_map":
{"<instruction given to the policy>": "<source instruction>"} builds the source from a whole other instruction
(any length; the source prefix runs with its own padding mask and positions). Only image regions (img / cam1 /
cam2) can then be patched. kv "coef": c patches tgt + c·(src − tgt) instead of replacing (c = 1); c < 0 pushes
the keys/values further from the source, e.g. c = 1 − α amplifies the given instruction's difference from the
source α times. T084: a source_map value may be a list of instructions — the source prefixes then run as one batch
(images repeated) and their keys/values are averaged (a reference that needs no knowledge of the scene's task,
e.g. the suite's training instructions); "" gives a blank instruction ("Task: ,"). Only kv patches then.
kv "pick": "nearest" (T084) uses, per sample, the one source whose values at the patch's layers × region are
closest (squared L2) to the given instruction's, skipping a source whose text is the given instruction itself.
Regions: word (positions whose token differs), text_other (other valid text tokens, <bos> included), text, img
(image tokens), cam1 / cam2 (agentview / wrist image tokens, 256 each), all, instr (T087: the instruction's own
tokens, between "Task: " and the next ",").
T088 (CALVIN, RLinf π0.5 checkpoints): prompts in the openpi pi0 text format "<bos>{instruction}\n" (no "Task: "
prefix, no state) are recognised by the missing "Task: "; the instruction is then everything before the final "\n"
and a source_map entry replaces the whole instruction. "Task: " prompts are handled exactly as before.
T089 (VLABench, three real cameras): region cam3 = the third camera's 256 tokens (empty, i.e. masked, in the
LIBERO / CALVIN layouts). VLABench slots: cam1 = "image" (camera 2), cam2 = "second_image" (camera 0), cam3 = wrist.
T087 options (task-pair study):
- source_map whose source has the same token count as the given prompt (one source): every region can be patched
  (word = the positions whose token differs). With a different count, image regions as before, plus kv "text" /
  "all" over all VLM layers: the action expert then also reads the source's text padding mask (the T071 hybrid).
- "pin": [{"region": r, "layers": [...]}] — after the patched prefix pass, the keys/values the action expert reads at
  region r of those layers are reset to a clean (unpatched) pass of the given prompt, e.g. resid patches at text
  while the action expert still reads A's text directly. Costs one more prefix pass per call. Any region, also with a
  source of another token count (the clean pass has the given prompt's own layout).
- resid "from": "target" — that layer's input at the region is set back to the clean pass of the given prompt
  (residual windows: B's residual entering layer s, A's again entering layer e + 1; entries of one layer apply in
  list order).
- "kv_steps": [k, ...] — the action expert reads the patched cache only at these denoising steps (0 = first of
  num_inference_steps) and the unpatched one at the others.
- "when": {"grasped": true | false, "steps": [s0, s1]} — patch only at the policy calls whose start matches
  (something held by both fingers; env step in [s0, s1)); run_eval fills CALL_STATE before every new action chunk.
  Other calls run exactly unpatched (no source pass).

KV-masking 0-b: "source": "twin" (instead of swap / source_map) — the source prefix is the same prompt on the images
of run_eval's CALL_STATE["twin_batch"] (the current state rendered without the SC_PERTURB perturbation); kv
"proj_complement": true with "proj" patches the part of Δv outside the subspace (v_tgt + Δv (I − U Uᵀ)).

SC_PATCH='<json>' (or a path):
    {"swap": [[" stove", " plate"]],
     "resid": [{"layer": 8, "region": "img"}],
     "kv": [{"layers": [14, 15, 16, 17], "region": "text"}],
     "mlp": [{"layer": 12, "region": "text", "mode": "feat", "top": 10}], "tc_root": "<transcoder dir>",
     "attn": [{"layer": 10, "region": "img"}]}
`common.load_policy` attaches it. SC_PATCH_LOG=<path> writes per-patch size statistics at exit.
"""

from __future__ import annotations

import atexit
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

REGIONS = ("word", "text_other", "text", "img", "cam1", "cam2", "cam3", "all", "instr")
IMG_REGIONS = ("img", "cam1", "cam2", "cam3")
N_IMG_TOK = 256  # SigLIP tokens per camera (224 px, patch 14)
TC_ROOT = "/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase1/full"
_ACTIVE: dict[int, dict[str, Any]] = {}
CALL_STATE: dict[str, Any] = {}  # T087 "when": filled by run_eval before every new action chunk


def _regions(tokens: Any, src_tokens: Any, lmask: Any, pad: Any, instr: Any = None) -> dict[str, Any]:
    b, lt = tokens.shape
    lp = pad.shape[1]
    off = lp - lt
    pad = pad.bool()
    word = torch.zeros(b, lp, dtype=torch.bool, device=pad.device)
    word[:, off:] = (tokens != src_tokens) & lmask.bool()
    text = torch.zeros_like(word)
    text[:, off:] = lmask.bool()
    ins = torch.zeros_like(word)
    if instr is not None:
        ins[:, off:] = instr.to(pad.device) & lmask.bool()
    img = pad.clone()
    img[:, off:] = False
    cam1, cam2, cam3 = img.clone(), img.clone(), img.clone()
    cam1[:, N_IMG_TOK:] = False
    cam2[:, :N_IMG_TOK] = False
    cam2[:, 2 * N_IMG_TOK:] = False
    cam3[:, : 2 * N_IMG_TOK] = False
    return {"word": word, "text_other": text & ~word, "text": text, "img": img, "cam1": cam1, "cam2": cam2,
            "cam3": cam3, "all": pad, "instr": ins}


def _instr_mask(tk: Any, tokens: Any, masks: Any) -> Any:
    """(B, Lt) bool: the tokens of the instruction (between "Task: " and the next ",") of each prompt."""
    out = torch.zeros(tokens.shape, dtype=torch.bool)
    for i in range(tokens.shape[0]):
        ids = tokens[i][masks[i].bool()].tolist()
        text = tk.decode(ids[1:])  # without <bos>
        if "Task: " in text:
            s = text.index("Task: ") + len("Task: ")
            e = text.index(",", s)
        else:  # T088: pi0 text format "{instruction}\n"
            assert text.endswith("\n"), f"neither 'Task: ' nor pi0 prompt format: {text!r}"
            s, e = 0, len(text) - 1
        offs = tk(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        assert len(offs) == len(ids) - 1, "instruction span: tokenisation differs from the prompt"
        for j, (a, b) in enumerate(offs):
            # a token overlapping the span with a visible character ("▁open" starts at the space before "open")
            if b > s and a < e and text[max(a, s) : min(b, e)].strip():
                out[i, 1 + j] = True
        assert out[i].any(), f"no instruction tokens in {text!r}"
    return out


def _when_ok(when: dict[str, Any] | None) -> bool:
    if not when:
        return True
    assert CALL_STATE, "patch 'when' needs run_eval's CALL_STATE (set before every new action chunk)"
    if "grasped" in when and bool(CALL_STATE["grasped"]) != bool(when["grasped"]):
        return False
    if "steps" in when:
        s0, s1 = when["steps"]
        return s0 <= int(CALL_STATE["step"]) < s1
    return True


def attach_patch(policy: Any, spec: dict[str, Any]) -> dict[str, Any]:
    from common import load_tokenizer

    model = policy.model
    pwe = model.paligemma_with_expert
    lm = pwe.paligemma.model.language_model
    tk = load_tokenizer()
    swaps = []
    src_map = dict(spec.get("source_map", {}))
    twin = spec.get("source") == "twin"  # KV-masking 0-b: source = the same prompt on the clean twin render
    assert twin + bool(src_map) + bool(spec.get("swap")) == 1, "give one of swap, source_map, source: twin"
    for a, b in spec.get("swap", []):
        ia, ib = tk.encode(a, add_special_tokens=False), tk.encode(b, add_special_tokens=False)
        assert len(ia) == len(ib) == 1, f"swap words must be single tokens: {a!r} {ia}, {b!r} {ib}"
        swaps.append((ia[0], ib[0]))
    resid = [dict(r) for r in spec.get("resid", [])]
    kv = [dict(k) for k in spec.get("kv", [])]
    mlp = [dict(m) for m in spec.get("mlp", [])]
    attn = [dict(m) for m in spec.get("attn", [])]
    pins = [dict(p) for p in spec.get("pin", [])]
    kv_steps = set(spec["kv_steps"]) if "kv_steps" in spec else None
    when = spec.get("when")
    for r in resid + kv + mlp + attn + pins:
        assert r["region"] in REGIONS, r
    src_lists = {t: ([v] if isinstance(v, str) else list(v)) for t, v in src_map.items()}
    n_src = max((len(v) for v in src_lists.values()), default=1)
    assert all(len(v) == n_src for v in src_lists.values()), "source lists of one spec must have equal length"
    assert n_src == 1 or not (resid or mlp or attn), "several sources (averaged): kv patches only"
    assert n_src == 1 or all(r["region"] in IMG_REGIONS for r in kv), "several sources: image regions only"
    n_layers = len(lm.layers)
    from lerobot.policies.common.vla_utils import make_att_2d_masks
    assert len({m["layer"] for m in mlp}) == len(mlp), "one mlp patch per layer"
    st: dict[str, Any] = {}
    stats: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    orig_embed, orig_fwd, orig_denoise = model.embed_prefix, pwe.forward, model.denoise_step

    def source_prompt(tokens: Any, masks: Any, j: int = 0) -> tuple[Any, Any]:
        src_tokens = torch.full_like(tokens, tk.pad_token_id)
        src_masks = torch.zeros_like(masks)
        for i in range(tokens.shape[0]):
            ids = tokens[i][masks[i].bool()].tolist()
            text = tk.decode(ids[1:])  # without <bos>
            assert tk.encode(text, add_special_tokens=True) == ids, "prompt does not round-trip through the tokenizer"
            if "Task: " in text:
                hits = [t for t in src_map if f"Task: {t}," in text]
                assert len(hits) == 1, f"no (or several) source_map instruction in {text!r}"
                new = tk.encode(text.replace(f"Task: {hits[0]},", f"Task: {src_lists[hits[0]][j]},", 1),
                                add_special_tokens=True)
            else:  # T088: pi0 text format "{instruction}\n"
                hits = [t for t in src_map if text == f"{t}\n"]
                assert len(hits) == 1, f"no source_map instruction equal to {text!r}"
                new = tk.encode(f"{src_lists[hits[0]][j]}\n", add_special_tokens=True)
            st.setdefault("src_self", {})[(j, i)] = src_lists[hits[0]][j] == hits[0]
            assert len(new) <= tokens.shape[1], "source prompt too long"
            src_tokens[i, : len(new)] = torch.tensor(new, device=tokens.device)
            src_masks[i, : len(new)] = 1
        stats["source"]["calls"] += 1
        return src_tokens, src_masks

    def embed_wrapped(images: Any, img_masks: Any, tokens: Any, masks: Any, *a: Any, **kw: Any) -> Any:
        st["active"] = _when_ok(when)
        if not st["active"]:  # T087 "when": this call runs unpatched
            stats["when"]["skipped"] += 1
            return orig_embed(images, img_masks, tokens, masks, *a, **kw)
        stats["when"]["patched"] += 1
        instr = _instr_mask(tk, tokens.cpu(), masks.cpu())
        if twin:  # same tokens; images of the unperturbed render of the same state (run_eval fills twin_batch)
            o = orig_embed(images, img_masks, tokens, masks, *a, **kw)
            tim, tmask = policy._preprocess_images(CALL_STATE["twin_batch"])
            st["src_embs"] = orig_embed(tim, tmask, tokens, masks, *a, **kw)[0]
            st["equal_len"] = True
            st["regions"] = _regions(tokens, tokens, masks, o[1], instr)
            stats["twin"]["calls"] += 1
            return o
        if src_map:
            srcs = [source_prompt(tokens, masks, j) for j in range(n_src)]  # batch row j·B + i: source j, sample i
            src_tokens, src_masks = torch.cat([x[0] for x in srcs]), torch.cat([x[1] for x in srcs])
            o = orig_embed(images, img_masks, tokens, masks, *a, **kw)
            if n_src > 1:
                assert all(x is None for x in (*a, *kw.values())), "several sources: no state history inputs"
                images, img_masks = [torch.cat([x] * n_src) for x in images], [torch.cat([x] * n_src) for x in img_masks]
            se, spad, satt = orig_embed(images, img_masks, src_tokens, src_masks, *a, **kw)[:3]
            st["src_embs"] = se
            m4 = model._prepare_attention_masks_4d(
                make_att_2d_masks(spad, satt), dtype=se.dtype if model.use_typed_attention_masks else None)
            st["src_kw"] = {"attention_mask": m4, "position_ids": torch.cumsum(spad, dim=1) - 1}
            eq = n_src == 1 and bool((src_masks == masks).all())  # T087: same token count → positions line up
            st["equal_len"] = eq
            st["regions"] = _regions(tokens, src_tokens if eq else tokens, masks, o[1], instr)
            if not eq:
                st["src_pad"] = spad.bool()
                txt = torch.zeros_like(o[1], dtype=torch.bool)
                txt[:, o[1].shape[1] - tokens.shape[1]:] = True  # the text block (same offset in both prompts)
                st["regions"]["text_union"] = txt & (o[1].bool() | st["src_pad"][: o[1].shape[0]])
                st["regions"]["all_union"] = o[1].bool() | st["src_pad"][: o[1].shape[0]]
            return o
        src_tokens = tokens.clone()
        n_swapped = 0
        for ia, ib in swaps:
            hit = (tokens == ia) & masks.bool()
            n_swapped += int(hit.sum())
            src_tokens[hit] = ib
        assert n_swapped > 0, "no swap word found in the instruction"
        o = orig_embed(images, img_masks, tokens, masks, *a, **kw)
        st["src_embs"] = orig_embed(images, img_masks, src_tokens, masks, *a, **kw)[0]
        st["equal_len"] = True
        st["regions"] = _regions(tokens, src_tokens, masks, o[1], instr)
        stats["swap"]["calls"] += 1
        stats["swap"]["n_swapped"] += n_swapped
        return o

    def layer_input(args: tuple, kwargs: dict) -> Any:
        return kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]

    def set_layer_input(args: tuple, kwargs: dict, h: Any) -> tuple:
        if "hidden_states" in kwargs:
            return args, {**kwargs, "hidden_states": h}
        return (h, *args[1:]), kwargs

    rec: dict[int, Any] = {}
    mode = {"m": None}
    resid_layers = sorted({r["layer"] for r in resid})

    rec_clean: dict[int, Any] = {}

    def pre_hook(L: int) -> Any:
        def hook(_m: Any, args: tuple, kwargs: dict) -> Any:
            if mode["m"] == "record":
                rec[L] = layer_input(args, kwargs).detach().clone()
                return None
            if mode["m"] == "clean":  # T087: the unpatched pass of the given prompt
                rec_clean[L] = layer_input(args, kwargs).detach().clone()
                return None
            if mode["m"] == "patch":
                h = layer_input(args, kwargs)
                for r in resid:
                    if r["layer"] != L:
                        continue
                    m = st["regions"][r["region"]][..., None]
                    frm = r.get("from", "source")  # T087: "target" = back to the unpatched given prompt
                    src = rec[L] if frm == "source" else rec_clean[L]
                    s = stats[f"resid L{L} {r['region']} {frm}"]
                    s["calls"] += 1
                    s["diff_norm"] += float(((src - h).float().norm(dim=-1) * m[..., 0]).sum())
                    s["n_pos"] += float(m.sum())
                    h = torch.where(m, src.to(h.dtype), h)
                return set_layer_input(args, kwargs, h)
            return None

        return hook

    handles = [lm.layers[L].register_forward_pre_hook(pre_hook(L), with_kwargs=True) for L in resid_layers
               if L < len(lm.layers)]
    handles += [lm.layers[m["layer"]].mlp.register_forward_hook(_mlp_hook(m, spec, mode, st, stats)) for m in mlp]
    handles += [lm.layers[m["layer"]].self_attn.register_forward_hook(_attn_hook(m, mode, st, stats)) for m in attn]

    def check_regions() -> None:  # T087: what a source of another token count allows
        if st.get("equal_len", True):
            return
        for r in resid + mlp + attn:  # pins reset to the clean pass of the given prompt: any region
            assert r["region"] in IMG_REGIONS, f"source of another token count: {r} needs equal lengths"
        for k in kv:
            if k["region"] in IMG_REGIONS:
                continue
            assert k["region"] in ("text", "all") and sorted(k["layers"]) == list(range(n_layers)), \
                f"source of another token count: kv {k['region']} only as text/all over every layer"

    def fwd_wrapped(*a: Any, **kw: Any) -> Any:
        emb = kw.get("inputs_embeds")
        if emb is None or emb[1] is not None or emb[0] is None:  # not the prefix pass
            return orig_fwd(*a, **kw)
        st["step"] = 0
        st.pop("ae_pad", None)
        st.pop("clean_cache", None)
        if not st.get("active", True):
            return orig_fwd(*a, **kw)
        check_regions()
        clean = None
        if pins or (kv_steps is not None and (resid or mlp or attn)) or any(r.get("from") == "target"
                                                                             for r in resid):
            mode["m"] = "clean"  # the unpatched prefix pass (resid hooks record it, the others are idle)
            _, clean = orig_fwd(*a, **kw)
            mode["m"] = None
        mode["m"] = "record"
        _, src_cache = orig_fwd(*a, **{**kw, "inputs_embeds": [st["src_embs"], None], **st.get("src_kw", {})})
        mode["m"] = "patch"
        out, cache = orig_fwd(*a, **kw)
        mode["m"] = None
        if kv_steps is not None:  # the cache read at the other denoising steps
            ref = clean if clean is not None else cache
            st["clean_layers"] = [tuple(x) for x in ref]  # (keys, values, sliding window) per layer, as listen_tools
        for p in pins:
            m = st["regions"][p["region"]][:, None, :, None]
            for L in p["layers"]:
                lay, cl = cache.layers[L], clean.layers[L]
                lay.keys = torch.where(m, cl.keys, lay.keys)
                lay.values = torch.where(m, cl.values, lay.values)
            stats[f"pin {p['region']}"]["calls"] += 1
        src_avg: dict[int, Any] = {}

        def src_layer(L: int) -> Any:  # the source cache of layer L, averaged over the sources
            if n_src == 1:
                return src_cache.layers[L]
            if L not in src_avg:
                sl = src_cache.layers[L]
                avg = (lambda t: t.float().view(n_src, -1, *t.shape[1:]).mean(0).to(t.dtype))
                src_avg[L] = type("SrcAvg", (), {"keys": avg(sl.keys), "values": avg(sl.values)})()
            return src_avg[L]

        def src_nearest(k: dict, m: Any) -> dict[int, Any]:  # per sample, the source closest to the target
            b = m.shape[0]
            dist = torch.zeros(n_src, b, device=m.device)
            for L in k["layers"]:
                sv = src_cache.layers[L].values.float().view(n_src, b, *cache.layers[L].values.shape[1:])
                dv = (sv - cache.layers[L].values.float()[None]) * m[None]
                dist += dv.pow(2).sum((2, 3, 4))
            for (j, i), is_self in st["src_self"].items():
                if is_self:
                    dist[j, i] = float("inf")
            jstar = dist.argmin(0)  # (b,)
            for j in jstar.tolist():
                stats[f"pick L{min(k['layers'])}-{max(k['layers'])} {k['region']}"][f"j{j}"] += 1
            rows = jstar * b + torch.arange(b, device=m.device)
            out_l = {}
            for L in k["layers"]:
                sl = src_cache.layers[L]
                out_l[L] = type("SrcPick", (), {"keys": sl.keys[rows], "values": sl.values[rows]})()
            return out_l

        for k in kv:
            reg = k["region"]
            if not st.get("equal_len", True) and reg in ("text", "all"):
                reg = "text_union" if reg == "text" else "all_union"  # positions either prompt uses
                spad = st["src_pad"]
                st["ae_pad"] = spad if k["region"] == "all" else torch.where(st["regions"]["text_union"], spad,
                                                                             st["regions"]["all"])
            m = st["regions"][reg][:, None, :, None]  # (B, 1, Lp, 1) over (B, heads, Lp, d)
            near = src_nearest(k, m) if (n_src > 1 and k.get("pick") == "nearest") else None
            for L in k["layers"]:
                lay = cache.layers[L]
                slay = near[L] if near is not None else src_layer(L)
                s = stats[f"kv L{min(k['layers'])}-{max(k['layers'])} {k['region']}"]
                s["calls"] += 1
                s["diff_norm"] += float(((slay.keys - lay.keys).float().norm(dim=-1) * m[..., 0]).sum())
                s["n_pos"] += float(m.sum()) * lay.keys.shape[1]
                if "record" in k:
                    dv = (slay.values.float() - lay.values.float())[m.expand_as(lay.values)].view(-1, lay.values.shape[-1])
                    acc = k.setdefault("_acc", {})
                    a2 = acc.setdefault(L, {"m2": 0.0, "sum": 0.0, "n": 0})
                    a2["m2"] = a2["m2"] + (dv.T @ dv).double().cpu()
                    a2["sum"] = a2["sum"] + dv.sum(0).double().cpu()
                    a2["n"] += dv.shape[0]
                if not k.get("apply", True):
                    continue
                part = k.get("part", "kv")  # "k" / "v": keys only (where to read) / values only (what is read)
                c = float(k.get("coef", 1.0))

                def mix(src: Any, tgt: Any, c: float = c) -> Any:
                    return src if c == 1.0 else (tgt.float() + c * (src.float() - tgt.float())).to(tgt.dtype)

                if part in ("k", "kv"):
                    lay.keys = torch.where(m, mix(slay.keys, lay.keys), lay.keys)
                if part in ("v", "kv"):
                    new_v = mix(slay.values, lay.values)
                    if "proj" in k or "proj_random" in k:
                        assert c == 1.0, "coef with proj is not supported"
                        U = _basis(k, L, lay.values.shape[-1]).to(lay.values.device)
                        dv = slay.values.float() - lay.values.float()
                        dvU = (dv @ U) @ U.T
                        if k.get("proj_complement"):  # KV-masking 0-b: the change outside the subspace instead
                            dvU = dv - dvU
                        new_v = (lay.values.float() + dvU).to(lay.values.dtype)
                    if "rotate" in k:  # T080 control: the same per-token change turned by a fixed random rotation
                        Q = _rotation(int(k["rotate"]), L, lay.values.shape[-1]).to(lay.values.device)
                        dv = slay.values.float() - lay.values.float()
                        new_v = (lay.values.float() + c * (dv @ Q)).to(lay.values.dtype)
                    lay.values = torch.where(m, new_v, lay.values)
        rec.clear()
        rec_clean.clear()
        for m in mlp + attn:
            m.pop("_rec", None)
        return out, cache

    def denoise_wrapped(prefix_pad_masks: Any, past_key_values: Any, x_t: Any, timestep: Any) -> Any:
        k = st.get("step", 0)
        st["step"] = k + 1
        if kv_steps is not None and st.get("active", True) and k not in kv_steps:  # T087: unpatched at this step
            if "clean_cache" not in st:
                from transformers.cache_utils import DynamicCache

                st["clean_cache"] = DynamicCache(tuple(st["clean_layers"]))
            stats["kv_steps"]["clean"] += 1
            return orig_denoise(prefix_pad_masks=prefix_pad_masks, past_key_values=st["clean_cache"], x_t=x_t,
                                timestep=timestep)
        if kv_steps is not None:
            stats["kv_steps"]["patched"] += 1
        pad = st.get("ae_pad", prefix_pad_masks)  # T087: the source's text padding (other token count)
        return orig_denoise(prefix_pad_masks=pad, past_key_values=past_key_values, x_t=x_t, timestep=timestep)

    model.embed_prefix = embed_wrapped
    pwe.forward = fwd_wrapped
    model.denoise_step = denoise_wrapped

    def detach() -> None:
        for h in handles:
            h.remove()
        del model.embed_prefix, pwe.forward, model.denoise_step  # back to the class methods

    st["detach"] = detach
    _ACTIVE[id(policy)] = st
    for k in kv:
        if "record" in k:
            atexit.register(_dump_record, k)
    if log := os.environ.get("SC_PATCH_LOG"):
        atexit.register(lambda: Path(log).write_text(json.dumps(
            {"spec": spec, "stats": {k: dict(v) for k, v in stats.items()}}, indent=1)))
    return {"patch": {"spec": spec, "n_hooks": len(handles)}}


def _mlp_hook(m: dict[str, Any], spec: dict[str, Any], mode: dict[str, Any], st: dict[str, Any],
              stats: Any) -> Any:
    tc = None
    if m.get("mode", "out") == "feat":
        from transcoder import Transcoder

        L = m["layer"]
        tc = Transcoder.load(Path(spec.get("tc_root", TC_ROOT)) / f"pg{L:02d}", "cpu").eval()
        m["_tc"] = tc
    gen = torch.Generator().manual_seed(int(m.get("seed", 0)))
    key = f"mlp L{m['layer']} {m['region']} {m.get('mode', 'out')}" + (
        f" top{m.get('top')} {m.get('pick', 'top')}" if tc is not None else "")

    def enc(x: Any) -> Any:  # dense feature activations (n, F)
        vals, idx, _ = tc.encode(x.float())
        return torch.zeros(x.shape[0], tc.W_dec.shape[0], device=x.device).scatter_(1, idx, vals)

    def hook(_mod: Any, inp: tuple, out: Any) -> Any:
        if tc is not None and tc.W_dec.device != out.device:
            tc.to(out.device)
        if mode["m"] == "record":
            region = st["regions"][m["region"]]
            m["_rec"] = enc(inp[0][region]) if tc is not None else out.detach().clone()
            return None
        if mode["m"] != "patch":
            return None
        region = st["regions"][m["region"]]
        s = stats[key]
        s["calls"] += 1
        s["n_pos"] += float(region.sum())
        if tc is None:
            s["diff_norm"] += float((m["_rec"] - out).float().norm(dim=-1)[region].sum())
            return torch.where(region[..., None], m["_rec"].to(out.dtype), out)
        diff = m["_rec"] - enc(inp[0][region])  # (P, F)
        score = diff.abs().sum(0)
        n_diff = int((score > 0).sum())
        top = m.get("top", "all")
        k = n_diff if top == "all" else min(int(top), n_diff)
        if m.get("pick", "top") == "random":
            cand = torch.nonzero(score > 0)[:, 0]
            chosen = cand[torch.randperm(len(cand), generator=gen)[:k].to(cand.device)]
        else:
            chosen = torch.topk(score, k).indices
        delta_all = diff @ tc.W_dec
        delta = diff[:, chosen] @ tc.W_dec[chosen]
        s["n_diff_feats"] += n_diff
        s["n_chosen"] += k
        s["delta_all_norm"] += float(delta_all.norm(dim=-1).sum())
        s["delta_norm"] += float(delta.norm(dim=-1).sum())
        s["captured"] += float(((delta * delta_all).sum(-1) / delta_all.pow(2).sum(-1).clamp_min(1e-12)).sum())
        y = out.clone()
        y[region] = (out[region].float() + delta).to(out.dtype)
        return y

    return hook


def _attn_hook(m: dict[str, Any], mode: dict[str, Any], st: dict[str, Any], stats: Any) -> Any:
    key = f"attn L{m['layer']} {m['region']}"

    def hook(_mod: Any, _inp: tuple, out: Any) -> Any:
        o = out[0] if isinstance(out, tuple) else out
        if mode["m"] == "record":
            m["_rec"] = o.detach().clone()
            return None
        if mode["m"] != "patch":
            return None
        region = st["regions"][m["region"]]
        s = stats[key]
        s["calls"] += 1
        s["n_pos"] += float(region.sum())
        s["diff_norm"] += float((m["_rec"] - o).float().norm(dim=-1)[region].sum())
        new = torch.where(region[..., None], m["_rec"].to(o.dtype), o)
        return (new, *out[1:]) if isinstance(out, tuple) else new

    return hook


_ROT: dict[tuple[int, int, int], Any] = {}


def _rotation(seed: int, L: int, d: int) -> Any:
    """A fixed random orthogonal d × d matrix per (seed, layer) (Haar: QR of a Gaussian, signs fixed)."""
    if (seed, L, d) not in _ROT:
        g = torch.Generator().manual_seed(seed * 100 + L)
        q, r = torch.linalg.qr(torch.randn(d, d, generator=g))
        _ROT[(seed, L, d)] = q * torch.sign(torch.diagonal(r))[None]
    return _ROT[(seed, L, d)]


def _basis(k: dict[str, Any], L: int, d: int) -> Any:
    cache = k.setdefault("_U", {})
    if L not in cache:
        n = int(k["k"])
        if "proj_random" in k:
            g = torch.Generator().manual_seed(int(k["proj_random"]) * 100 + L)
            q, _ = torch.linalg.qr(torch.randn(d, n, generator=g))
            cache[L] = q
        else:
            import numpy as np

            cache[L] = torch.from_numpy(np.load(k["proj"])[f"U{L}"][:, :n]).float()
    return cache[L]


def _dump_record(k: dict[str, Any]) -> None:
    import numpy as np

    out = {}
    for L, a in k.get("_acc", {}).items():
        out[f"m2_{L}"] = a["m2"].numpy()
        out[f"sum_{L}"] = a["sum"].numpy()
        out[f"n_{L}"] = np.array(a["n"])
    np.savez(k["record"], **out)


def detach_patch(policy: Any) -> None:
    _ACTIVE.pop(id(policy))["detach"]()


def patch_from_env(policy: Any, raw: str) -> dict[str, Any]:
    spec = json.loads(Path(raw).read_text() if not raw.lstrip().startswith("{") else raw)
    return attach_patch(policy, spec)
