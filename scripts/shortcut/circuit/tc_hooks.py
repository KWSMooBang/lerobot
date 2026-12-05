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
