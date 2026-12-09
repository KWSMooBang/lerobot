"""Replace π0.5 MLPs by their transcoders (no error term) inside the real policy — for closed-loop checks.

`attach(policy, root, scope)` registers forward hooks on `layers[L].mlp` (VLM 0–16 and/or action expert
0–17) that return TC(x̃) instead of the MLP output. The action expert's FiLM time t = 1 − k/num_steps is
tracked per layer by counting calls since the last `embed_prefix` (one call per denoising step).

`common.load_policy` calls this when SC_TC_REPLACE="<transcoder dir>:<all|vlm|ae>" is set and records it
in the inference meta.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from transcoder import Transcoder

SCOPES = {"all": ("pre", "suf"), "vlm": ("pre",), "ae": ("suf",)}


def attach(policy: Any, root: str | Path, scope: str = "all", device: str | None = None) -> list[Any]:
    root = Path(root)
    model = policy.model
    pwe = model.paligemma_with_expert
    lm_layers, ae_layers = pwe.paligemma.model.language_model.layers, pwe.gemma_expert.model.layers
    dev = device or str(next(model.parameters()).device)
    n_steps = model.config.num_inference_steps
    st: dict[str, Any] = {"k": {L: 0 for L in range(len(ae_layers))}}
    orig_embed = model.embed_prefix

    def embed_wrapped(*a: Any, **kw: Any) -> Any:
        st["k"] = {L: 0 for L in range(len(ae_layers))}
        return orig_embed(*a, **kw)

    model.embed_prefix = embed_wrapped

    def mk(tc: Transcoder, stream: str, L: int) -> Any:
        def hook(_m: Any, inp: tuple, out: Any) -> Any:
            x = inp[0]
            b, n, d = x.shape
            t = None
            if stream == "suf":
                t = torch.full((b * n,), 1.0 - st["k"][L] / n_steps, device=dev)
                st["k"][L] += 1
            with torch.no_grad():
                y = tc(x.reshape(-1, d).float().to(dev), t)
            return y.reshape(b, n, -1).to(out.device, out.dtype)

        return hook

    handles = []
    if "pre" in SCOPES[scope]:
        for L in range(17):
            tc = Transcoder.load(root / f"pg{L:02d}", dev).eval()
            handles.append(lm_layers[L].mlp.register_forward_hook(mk(tc, "pre", L)))
    if "suf" in SCOPES[scope]:
        for L in range(len(ae_layers)):
            tc = Transcoder.load(root / f"ae{L:02d}", dev).eval()
            handles.append(ae_layers[L].mlp.register_forward_hook(mk(tc, "suf", L)))
    return handles


def from_env(policy: Any, spec: str) -> dict[str, Any]:
    root, _, scope = spec.rpartition(":")
    if scope not in SCOPES:
        root, scope = spec, "all"
    hs = attach(policy, root, scope)
    return {"tc_replace": {"root": root, "scope": scope, "n_hooks": len(hs)}}


# ---------------------------------------------------------------- single-feature edits (phase 5, T055)
#
# SC_FEAT_EDIT='<json>' (or a path to a .json file):
#   {"tc_root": "<transcoder dir>",
#    "edits": [{"site": "pre15" | "suf7", "feature": 27711,
#               "op": "ablate" | "scale" | "set" | "add", "value": <float>,
#               "region": "all" | "img" | "cam1" | "cam2" | "text" | "instr" | "word:<w>",   (VLM only)
#               "rand": false}]}
# The edit is applied to the real MLP output y (the transcoder error stays in): with a = the feature's TopK
# activation on the real MLP input,
#   ablate: y − a·W_dec[f]      scale s: y + (s−1)·a·W_dec[f]
#   set v:  y + (v − a)·W_dec[f] on the region      add v: y + v·W_dec[f] on the region
# rand: same coefficients along a fixed random direction with ‖W_dec[f]‖ (control).
# ablate / scale act where the feature is active (region still restricts them). "text" = valid language
# tokens without <bos>; "instr" = the instruction between "Task:" and ", State"; "word:<w>" = tokens equal to
# " <w>". SC_FEAT_EDIT_LOG=<path> writes per-edit activation statistics at exit.

OPS = ("ablate", "scale", "set", "add")


def _region_masks(st: dict[str, Any], tok_ids: dict[str, Any], lp: int, dev: Any) -> dict[str, Any]:
    """(B, lp) bool masks per region name used by the edits; computed once per prefix pass."""
    tokens, lmask, pad = st["tokens"], st["lmask"].bool(), st["pad"].bool()
    b, lt = tokens.shape
    off = lp - lt
    pos = torch.arange(lp, device=dev)[None].expand(b, lp)
    text = torch.zeros(b, lp, dtype=torch.bool, device=dev)
    text[:, off + 1:] = lmask[:, 1:]
    out = {"all": pad, "img": pad & (pos < off), "cam1": pad & (pos < 256), "cam2": pad & (pos >= 256) & (pos < 512),
           "text": text}
    instr = torch.zeros_like(text)
    comma, state = tok_ids.get("comma"), tok_ids.get("state")
    for i in range(b if comma is not None else 0):
        tk = tokens[i].tolist()
        end = next((j for j in range(3, lt - 1) if tk[j] == comma and tk[j + 1] == state), None)
        if end is not None:
            instr[i, off + 3: off + end] = True  # <bos> "Task" ":" | instruction | "," " State"
    out["instr"] = instr
    for w, tid in tok_ids["words"].items():
        m = torch.zeros_like(text)
        m[:, off:] = (tokens == tid) & lmask
        out[f"word:{w}"] = m
    return out


def attach_edit(policy: Any, spec: dict[str, Any], device: str | None = None,
                handles_out: list | None = None) -> dict[str, Any]:
    """Register the edit hooks. handles_out (optional) receives the hook handles and, last, a callable that
    restores model.embed_prefix — so a caller can remove the edit again (T073 open-loop bundle tests)."""
    import atexit
    import json
    import os
    from collections import defaultdict

    root = Path(spec["tc_root"])
    model = policy.model
    pwe = model.paligemma_with_expert
    layers = {"pre": pwe.paligemma.model.language_model.layers, "suf": pwe.gemma_expert.model.layers}
    dev = device or str(next(model.parameters()).device)
    n_steps = model.config.num_inference_steps
    by_site: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    words = set()
    for i, e in enumerate(spec["edits"]):
        assert e["op"] in OPS, e
        s, L = e["site"][:3], int(e["site"][3:])
        reg = e.get("region", "all")
        assert s == "pre" or reg == "all", "action-expert edits act on all action tokens"
        if reg.startswith("word:"):
            words.add(reg[5:])
        by_site[(s, L)].append(dict(e, stream=s, layer=L, region=reg, uid=i))
    tok_ids: dict[str, Any] = {"words": {}}
    if any(e["region"] in ("instr",) or e["region"].startswith("word:") for v in by_site.values() for e in v):
        from common import load_tokenizer

        tk = load_tokenizer()
        enc = lambda s_: tk.encode(s_, add_special_tokens=False)  # noqa: E731
        tok_ids["comma"], tok_ids["state"] = enc(",")[-1], enc(", State")[-1]
        for w in words:
            ids = enc(" " + w)
            assert len(ids) == 1, f"word:{w} is {len(ids)} tokens"
            tok_ids["words"][w] = ids[0]
    st: dict[str, Any] = {"k": defaultdict(int)}
    stats: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    orig_embed = model.embed_prefix

    def embed_wrapped(images: Any, img_masks: Any, tokens: Any, masks: Any, *a: Any, **kw: Any) -> Any:
        o = orig_embed(images, img_masks, tokens, masks, *a, **kw)
        st.update(tokens=tokens, lmask=masks, pad=o[1], k=defaultdict(int), regions=None)
        return o

    model.embed_prefix = embed_wrapped
    handles = []
    for (s, L), eds in by_site.items():
        tc = Transcoder.load(root / f"{'pg' if s == 'pre' else 'ae'}{L:02d}", dev).eval()
        feats = torch.tensor([e["feature"] for e in eds], device=dev)
        dirs = tc.W_dec.detach()[feats].float().clone()  # (nE, d)
        tc.W_dec.data = torch.empty(0, device=dev)  # encode only: free the decoder (memory, 2 runs per GPU)
        for j, e in enumerate(eds):
            if e.get("rand"):
                g = torch.Generator().manual_seed(1000 + int(e["feature"]))
                u = torch.randn(dirs.shape[1], generator=g).to(dev)
                dirs[j] = u / u.norm() * dirs[j].norm()

        def hook(_m: Any, inp: tuple, out: Any, tc: Any = tc, feats: Any = feats, dirs: Any = dirs, eds: Any = eds,
                 s: str = s, L: int = L) -> Any:
            x = inp[0]
            b, n, d = x.shape
            t = None
            if s == "suf":
                t = torch.full((b * n,), 1.0 - st["k"][L] / n_steps, device=dev)
                st["k"][L] += 1
            with torch.no_grad():
                vals, idx, _ = tc.encode(x.reshape(-1, d).to(dev).float(), t)
                act = ((idx[:, :, None] == feats[None, None]) * vals[:, :, None]).sum(1).reshape(b, n, -1)
                if s == "pre":
                    if st.get("regions") is None:
                        st["regions"] = _region_masks(st, tok_ids, n, dev)
                coef = torch.zeros_like(act)
                for j, e in enumerate(eds):
                    a = act[..., j]
                    m = st["regions"][e["region"]].float() if s == "pre" else torch.ones_like(a)
                    v = float(e.get("value", 0.0))
                    c = {"ablate": -a, "scale": (v - 1) * a, "set": v - a, "add": torch.full_like(a, v)}[e["op"]]
                    coef[..., j] = c * m
                    sj = stats[e["uid"]]
                    sj["calls"] += 1
                    sj["act_sum"] += float((a * m).sum())
                    sj["act_max"] = max(sj["act_max"], float((a * m).max()))
                    sj["n_active"] += float(((a > 0).float() * m).sum())
                    sj["n_region"] += float(m.sum())
                    sj["coef_abs_sum"] += float(coef[..., j].abs().sum())
                y = out.float() + (coef @ dirs).to(out.device)
            return y.to(out.dtype)

        handles.append(layers[s][L].mlp.register_forward_hook(hook))
    if handles_out is not None:
        handles_out.extend(handles)
        handles_out.append(lambda: setattr(model, "embed_prefix", orig_embed))
    if log := os.environ.get("SC_FEAT_EDIT_LOG"):
        def dump() -> None:
            Path(log).write_text(json.dumps({"spec": spec, "stats": {str(k): dict(v) for k, v in stats.items()}},
                                            indent=1))
        atexit.register(dump)
    return {"feat_edit": {"spec": spec, "n_hooks": len(handles)}}


def edit_from_env(policy: Any, raw: str) -> dict[str, Any]:
    import json

    spec = json.loads(Path(raw).read_text() if not raw.lstrip().startswith("{") else raw)
    return attach_edit(policy, spec)
