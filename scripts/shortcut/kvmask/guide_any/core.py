"""Model-agnostic KV-masking guidance engine (inference only).

The π0.5-specific implementation is `kvmask/guide_hooks.py`; this module is the same method written against an
abstract "action generator reads a context through attention sites" interface, so that one spec runs on any
flow-matching VLA whose action tokens attend to vision-language context tokens:

- a *site* is one attention operation in which action (query) rows read context (key) columns: a shared layer of a
  π0-style action expert, a cross-attention block of a GR00T-style DiT, a per-layer cross-attention of MolmoAct2's
  action expert, ...;
- a *region* names a set of context columns at a site (`cam1`, `cam2`, ... = one camera's image tokens, `text`,
  `state`, `all`); regions are per site because some models give different sites different contexts (GR00T N1.7:
  text-only and image-only cross-attention blocks);
- a *denoising step* is one call of the model's velocity (or clean-action) function.

Per step and per guidance term the engine runs the step function once more with chosen (site, region) columns
removed from the action rows' attention and combines  ṽ = v + Σ_i w_i (v − v_i)  on the first `dims` action dims.
Terms choose cells as in guide_hooks:
  {"mask": [{"region": "cam2", "sites": [3, 4]}], "w": 2}        fixed cells ("layers" is an alias of "sites")
  {"thresh": 0.05, "w": 2, "thresh_regions": [...]}               cells whose influence share at this step is ≥ θ
  {"thresh": 0.05, "below": true, ...}                            cells whose share is < θ
  {"thresh_rel": 4, "w": 2}                                       cells whose share is ≥ c × the mean share (c / n):
                                                                  θ scaled by the model's number of cells n
  {"cum": 0.3, "w": 2}                                            the fewest top cells holding ≥ 30 % of the influence
  {"topk": 4, "w": 2}                                             the k most influential cells
  {"ctx": "img_no_text", "w": 5}                                  not a cell selection: the extra pass reads the
                                                                  adapter's alternative context (GR00T: image tokens
                                                                  blocked from the text in the vl self-attention,
                                                                  PSG's grounding cut v_g)
(π0.5 has 18 layers × 4 regions = 72 cells, where θ = 0.05 ≈ 3.6 × mean share; models with more sites spread the
influence over more cells, so θ alone does not transfer: thresh_rel / cum / topk do.)
influence E(site, region) = attention mass of the action rows on the region (mean over heads and rows, from the
unmasked pass) × mean ‖v‖ of the region's value vectors; share = E / Σ E over every (site, region) pair present.
Top-level "steps" (and a term's own "steps") restrict guidance to those denoising steps (0 = the first, pure noise);
"dims" (default: the adapter's) sets how many leading action dims are guided.

An adapter (kvmask/guide_any/adapters.py) connects a policy: it labels the context columns of every site
(`set_regions`), calls `record(site, mass, vnorm)` from its attention hooks while `mode == "record"`, applies
`cols(site)` (B, P) bool masks while `mode == "mask"`, and routes every denoising step through `step(fn, *args)`.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any

import torch


SELECTORS = ("mask", "thresh", "thresh_rel", "cum", "topk", "ctx")


class GuideEngine:
    def __init__(self, spec: dict[str, Any], sites: list[Any], dims: int) -> None:
        self.spec = spec
        self.sites = list(sites)
        self.terms = [dict(t) for t in spec.get("terms", [])]
        for t in self.terms:
            kinds = [k for k in SELECTORS if k in t]
            assert len(kinds) == 1, f"a term has exactly one of {SELECTORS}: {t}"
            for c in t.get("mask", []):
                c.setdefault("sites", c.get("layers"))
                assert c["sites"] is not None and all(s in self.sites for s in c["sites"]), (c, self.sites)
        self.steps = set(spec["steps"]) if "steps" in spec else None
        self.ctx: str | None = None
        self.dims = int(spec.get("dims", dims))
        self.k = 0
        self.mode: str | None = None
        self.regs: dict[Any, dict[str, torch.Tensor]] = {}  # site → region → (B, P) bool
        self.mass: dict[Any, torch.Tensor] = {}
        self.vnorm: dict[Any, torch.Tensor] = {}
        self._cols: dict[Any, torch.Tensor] = {}
        self.stats: dict[str, float] = defaultdict(float)

    # ---- adapter side -------------------------------------------------------------------------------------------
    def begin_sample(self) -> None:
        """A new action chunk: denoising step counter back to 0."""
        self.k = 0
        self.stats["samples"] += 1

    def set_regions(self, regs: dict[Any, dict[str, torch.Tensor]]) -> None:
        self.regs = regs

    def record(self, site: Any, mass: torch.Tensor, vnorm: torch.Tensor) -> None:
        """(B, P) action-row attention mass on each context column and ‖v‖ of each column (unmasked pass)."""
        self.mass[site] = mass.float()
        self.vnorm[site] = vnorm.float()

    def cols(self, site: Any) -> torch.Tensor | None:
        return self._cols.get(site) if self.mode == "mask" else None

    # ---- cell selection -----------------------------------------------------------------------------------------
    def _fixed(self, t: dict) -> dict[Any, torch.Tensor]:
        out: dict[Any, torch.Tensor] = {}
        for c in t["mask"]:
            for s in c["sites"]:
                r = self.regs[s].get(c["region"])
                if r is None:
                    continue
                out[s] = out[s] | r if s in out else r.clone()
        return out

    def _thresh(self, t: dict) -> dict[Any, torch.Tensor]:
        pairs, E = [], []
        for s in self.sites:
            if s not in self.mass:
                continue
            for r, col in self.regs[s].items():
                if r in ("all",) or (t.get("thresh_regions") and r not in t["thresh_regions"]):
                    continue
                colf = col.float()
                n = colf.sum(-1).clamp(min=1)
                E.append((self.mass[s] * colf).sum(-1) * (self.vnorm[s] * colf).sum(-1) / n)  # (B,)
                pairs.append((s, r))
        if not pairs:
            return {}
        Et = torch.stack(E, -1)  # (B, n_pairs)
        share = Et / Et.sum(-1, keepdim=True).clamp(min=1e-12)
        n = share.shape[-1]
        if "cum" in t or "topk" in t:
            order = share.argsort(-1, descending=True)
            ranked = share.gather(-1, order)
            if "cum" in t:
                keep = (ranked.cumsum(-1) - ranked) < float(t["cum"])  # include the cell that crosses the mark
            else:
                keep = torch.arange(n, device=share.device)[None] < int(t["topk"])
            sel = torch.zeros_like(share, dtype=torch.bool).scatter(-1, order, keep)
        else:
            th = float(t["thresh_rel"]) / n if "thresh_rel" in t else float(t["thresh"])
            sel = share < th if t.get("below") else share >= th
        self.stats["share_max"] += float(share.max(-1).values.sum())
        out: dict[Any, torch.Tensor] = {}
        for j, (s, r) in enumerate(pairs):
            m = sel[:, j][:, None] & self.regs[s][r]
            self.stats[f"sel_{r}_{s}"] += float(sel[:, j].float().sum())
            if bool(m.any()):
                out[s] = out[s] | m if s in out else m
        self.stats["thresh_samples"] += sel.shape[0]
        self.stats["thresh_cells"] += float(sel.float().sum())
        return out

    # ---- the guided step ----------------------------------------------------------------------------------------
    def _on(self, t: dict, k: int) -> bool:
        s = t.get("steps", self.steps)
        return s is None or k in s

    def step(self, fn: Callable[..., torch.Tensor], *a: Any, **kw: Any) -> torch.Tensor:
        k = self.k
        self.k += 1
        active = [t for t in self.terms if self._on(t, k)]
        if not active:
            self.mode = None
            return fn(*a, **kw)
        self.mode = "record" if any("mask" not in t and "ctx" not in t for t in active) else None
        self.mass, self.vnorm = {}, {}
        v = fn(*a, **kw)
        out = v.clone()
        d = self.dims
        for t in active:
            if "ctx" in t:  # the adapter swaps in an alternative context (e.g. image tokens that never read the text)
                self._cols, self.ctx = {}, t["ctx"]
                self.mode = "ctx"
                vi = fn(*a, **kw)
                self.ctx = None
                out[..., :d] = out[..., :d] + t["w"] * (v[..., :d] - vi[..., :d])
                self.stats["ctx_terms"] += 1
                self.stats["dv_norm_ctx"] += float((v[..., :d] - vi[..., :d]).float().norm(dim=-1).mean())
                continue
            self._cols = self._fixed(t) if "mask" in t else self._thresh(t)
            self.mode = "mask"
            if not self._cols:  # nothing selected: v_i = v, the term adds nothing
                self.stats["empty_terms"] += 1
                continue
            vi = fn(*a, **kw)
            out[..., :d] = out[..., :d] + t["w"] * (v[..., :d] - vi[..., :d])
            self.stats["guided_terms"] += 1
            self.stats["dv_norm"] += float((v[..., :d] - vi[..., :d]).float().norm(dim=-1).mean())
        self.mode = None
        self._cols = {}
        self.stats["guided_steps"] += 1
        return out


def attention_mass(q: torch.Tensor, k: torch.Tensor, scale: float, add_mask: torch.Tensor | None,
                   rows: slice | None = None) -> torch.Tensor:
    """(B, P) attention mass on each key column, mean over heads and (selected) query rows.
    q: (B, H, Q, d), k: (B, Hk, P, d) (GQA heads repeated), add_mask: additive, broadcastable to (B, H, Q, P)."""
    if k.shape[1] != q.shape[1]:
        k = k.repeat_interleave(q.shape[1] // k.shape[1], 1)
    logits = (q.float() @ k.float().transpose(-1, -2)) * scale
    if add_mask is not None:
        logits = logits + add_mask.float()
    p = logits.softmax(-1)
    if rows is not None:
        p = p[:, :, rows]
    return p.mean((1, 2))


def bool_to_additive(keep: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """(B, ..., P) bool keep-mask → additive mask (0 keep, very negative drop)."""
    return torch.where(keep, torch.zeros((), dtype=dtype, device=keep.device),
                       torch.full((), torch.finfo(dtype).min, dtype=dtype, device=keep.device))


def runs(mask_row: torch.Tensor) -> list[tuple[int, int]]:
    """[(start, end)) of the contiguous True runs of a 1-D bool tensor."""
    m = mask_row.to(torch.int8).cpu()
    d = torch.diff(torch.cat([torch.zeros(1, dtype=torch.int8), m, torch.zeros(1, dtype=torch.int8)]))
    starts = (d == 1).nonzero().flatten().tolist()
    ends = (d == -1).nonzero().flatten().tolist()
    return list(zip(starts, ends, strict=True))
