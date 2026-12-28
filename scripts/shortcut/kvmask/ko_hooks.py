"""KV-masking stage 0-c: attention knockout of the action expert's reads of the VLM cache.

At inference the action expert (gemma_expert) attends, at every layer, to the prefix keys/values of the same VLM
layer plus its own suffix. A knockout removes chosen prefix positions from that softmax at chosen action-expert
layers: the additive attention mask entry becomes the openpi mask value (as for padding), so the other positions
share the probability. The VLM prefix pass itself is untouched; only what the action expert can read changes.
This is the inference-time form of the training mask planned for KV-masking training.

Regions (prompt "Task: {instr}, State: {state};\\nAction: ", or openpi's "{instr}\\n" — official pi05_libero, no state):
  cam1 (agentview, 256) · cam2 (wrist, 256) · cam3 · img (all image tokens) · instr (the instruction's tokens)
  · state (the discretised state tokens) · textrest (other text: <bos>, "Task:", ", State:", ";\\nAction:")
  · text (all valid text tokens)

SC_KO='<json>' (or a path):
  {"ko": [{"region": "cam2", "layers": [12, 13, 14, 15]}, ...],   # entries are OR-ed per layer
   "steps": [0, 1, ...]}                                          # optional: denoising steps (0 = first) to apply
`common.load_policy` attaches it. SC_KO_LOG=<path> writes call counts and the masked fraction at exit.
"""

from __future__ import annotations

import atexit
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

REGIONS = ("cam1", "cam2", "cam3", "img", "instr", "state", "textrest", "text")
N_IMG_TOK = 256


def _text_spans(tk: Any, tokens: Any, masks: Any) -> tuple[Any, Any]:
    """(B, Lt) bool masks of the instruction tokens and the state tokens of each prompt."""
    ins = torch.zeros(tokens.shape, dtype=torch.bool)
    sta = torch.zeros(tokens.shape, dtype=torch.bool)
    for i in range(tokens.shape[0]):
        ids = tokens[i][masks[i].bool()].tolist()
        text = tk.decode(ids[1:])  # without <bos>
        if not text.startswith("Task: "):  # openpi pi0 format "{instruction}\n" (official pi05_libero: no state)
            assert text.endswith("\n"), f"neither 'Task: ' nor pi0 prompt format: {text!r}"
            s_i, e_i, s_s, e_s = 0, len(text) - 1, -1, -1
        elif ", State: " in text:
            s_i = len("Task: ")
            e_i = text.index(", State: ")
            s_s = e_i + len(", State: ")
            e_s = text.index(";", s_s)
        else:  # no state in the prompt
            s_i = len("Task: ")
            e_i = text.index(";")
            s_s = e_s = -1
        offs = tk(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        assert len(offs) == len(ids) - 1, "tokenisation differs from the prompt"
        for j, (a, b) in enumerate(offs):
            if b > s_i and a < e_i and text[max(a, s_i) : min(b, e_i)].strip():
                ins[i, 1 + j] = True
            if s_s >= 0 and b > s_s and a < e_s and text[max(a, s_s) : min(b, e_s)].strip():
                sta[i, 1 + j] = True
        assert ins[i].any(), f"no instruction tokens in {text!r}"
    return ins, sta


def region_masks(tk: Any, tokens: Any, masks: Any, pad: Any) -> dict[str, Any]:
    """(B, P) bool per region over the prefix positions (images first, then text)."""
    b, lt = tokens.shape
    lp = pad.shape[1]
    off = lp - lt
    pad = pad.bool()
    ins_t, sta_t = _text_spans(tk, tokens.cpu(), masks.cpu())
    text = torch.zeros_like(pad)
    text[:, off:] = masks.bool()
    ins = torch.zeros_like(pad)
    ins[:, off:] = ins_t.to(pad.device) & masks.bool()
    sta = torch.zeros_like(pad)
    sta[:, off:] = sta_t.to(pad.device) & masks.bool()
    img = pad.clone()
    img[:, off:] = False
    out = {"img": img, "text": text, "instr": ins, "state": sta, "textrest": text & ~ins & ~sta}
    for c in range(3):
        m = img.clone()
        m[:, : c * N_IMG_TOK] = False
        m[:, (c + 1) * N_IMG_TOK :] = False
        out[f"cam{c + 1}"] = m
    return out


def attach_ko(policy: Any, spec: dict[str, Any]) -> dict[str, Any]:
    from common import load_tokenizer
    from lerobot.policies.common.vla_utils import OPENPI_ATTENTION_MASK_VALUE

    model = policy.model
    expert_layers = model.paligemma_with_expert.gemma_expert.model.layers
    tk = load_tokenizer()
    entries = [dict(e) for e in spec["ko"]]
    for e in entries:
        assert e["region"] in REGIONS, e
        assert all(0 <= L < len(expert_layers) for L in e["layers"]), e
    steps = set(spec["steps"]) if "steps" in spec else None
    by_layer: dict[int, list[str]] = defaultdict(list)
    for e in entries:
        for L in e["layers"]:
            by_layer[L].append(e["region"])
    st: dict[str, Any] = {"k": 0}
    stats: dict[str, float] = defaultdict(float)
    orig_embed, orig_denoise = model.embed_prefix, model.denoise_step

    def embed_wrapped(images: Any, img_masks: Any, tokens: Any, masks: Any, *a: Any, **kw: Any) -> Any:
        out = orig_embed(images, img_masks, tokens, masks, *a, **kw)
        pad = out[1]
        reg = region_masks(tk, tokens, masks, pad)
        st["cols"] = {L: torch.stack([reg[r] for r in rs]).any(0) & pad.bool() for L, rs in by_layer.items()}
        st["P"] = pad.shape[1]
        st["k"] = 0
        stats["calls"] += 1
        for L, c in st["cols"].items():
            stats[f"frac_L{L}"] += float(c.float().sum() / pad.bool().float().sum())
        return out

    def denoise_wrapped(*a: Any, **kw: Any) -> Any:
        st["on"] = steps is None or st["k"] in steps
        try:
            return orig_denoise(*a, **kw)
        finally:
            st["k"] += 1

    def pre_hook(L: int) -> Any:
        def hook(_m: Any, args: tuple, kwargs: dict) -> Any:
            if not st.get("on", False) or "cols" not in st:
                return None
            m = kwargs.get("attention_mask")
            assert m is not None and m.dim() == 4, "knockout expects the 4D additive mask"
            P = st["P"]
            assert m.shape[-1] > P, "knockout only applies to suffix passes that read the prefix cache"
            cols = st["cols"][L]  # (B, P)
            m = m.clone()
            pre = m[..., :P]
            m[..., :P] = torch.where(cols[:, None, None, :], torch.as_tensor(OPENPI_ATTENTION_MASK_VALUE,
                                                                              dtype=m.dtype, device=m.device), pre)
            kwargs["attention_mask"] = m
            stats["masked_reads"] += 1
            return args, kwargs

        return hook

    handles = [expert_layers[L].self_attn.register_forward_pre_hook(pre_hook(L), with_kwargs=True)
               for L in sorted(by_layer)]
    model.embed_prefix = embed_wrapped
    model.denoise_step = denoise_wrapped

    def detach() -> None:
        for h in handles:
            h.remove()
        del model.embed_prefix, model.denoise_step

    policy._ko_detach = detach
    return {"stats": stats, "spec": spec}


def ko_from_env(policy: Any, raw: str) -> dict[str, Any]:
    spec = json.loads(Path(raw).read_text() if not raw.lstrip().startswith("{") else raw)
    h = attach_ko(policy, spec)
    if log := os.environ.get("SC_KO_LOG"):
        def dump() -> None:
            s = dict(h["stats"])
            n = max(s.get("calls", 0), 1)
            s.update({k: v / n for k, v in s.items() if k.startswith("frac_")})
            Path(log).write_text(json.dumps({"spec": spec, "stats": s}, indent=1))

        atexit.register(dump)
    return {"ko": spec}
