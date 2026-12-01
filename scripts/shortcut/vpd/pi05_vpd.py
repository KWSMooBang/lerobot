"""VPD (Bushnaq et al. 2026) on π0.5 attention: the port of `nano_param_decomp_run.py` (vendored next to this
file, MIT) to lerobot's PI05Pytorch. Design and deviations: PREREG.md in this folder.

What changes against the LM reference, and where:

  PiComponentLinear   replaces a q/k/v/o `nn.Linear` inside the joint layer (`compute_layer_complete`). Target mode
                      is `F.linear` with the frozen weight, i.e. the original Linear bit for bit (the HF KV-cache
                      inference path goes through it too). Component mode computes the ablated weight as
                      "target − ablation":  W'x = Wx − Σ_c (1−m_c) U_c V_cᵀ x − (1−m_Δ) Δ x,  Δ = W − (VU)ᵀ.
                      This is algebraically the reference's Σ_c m_c U_c V_cᵀ x + m_Δ Δ x, but the m = 1 case
                      adds an exact zero to the bf16 target output, so "all masks 1 + Δ" is bit-exact. The
                      ablation term runs in fp32 (autocast off); the sum is cast back to the model dtype.
  JointStack          the 18 joint PaliGemma + action-expert layers, the expert's final adaRMS norm and
                      `action_out_proj`. A training-style joint forward (prefix + suffix at (x_t, t)) runs the
                      layers before the first decomposed layer once without grad (`prepare`) and caches their
                      output; every masked forward restarts there, one `checkpoint` per layer. The mask tensors are
                      checkpoint inputs, so the backward recompute sees the same masks.
  velocity_divergence D = mean_{b, k<50, d<7} (v' − v)² / σ²_d,  σ²_d = per-dim variance of the target velocity
                      on a fixed calibration set (`calibrate_inv_var`). Replaces KL on logits.
  PiCITransformer     the `global_shared_transformer` over the joint sequence [prefix ; suffix]: per-stream input
                      projections (= one projection of the zero-padded concatenation), one bidirectional RoPE
                      transformer with padding keys masked, per-stream output heads (each position emits CIs only
                      for its own stream's subcomponents). q/k/v of one layer share one input (the normed hidden
                      state), which enters once.
  losses              importance/frequency minimality over valid positions only (padding and the empty camera
                      excluded); stochastic subset recon with uniform-k-subset routing drawn per joint position
                      among that position's stream; persistent PGD with per-stream [B, S_stream, C+1] sources.
"""

from __future__ import annotations

import hashlib
import math
import sys
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import nano_param_decomp_run as ref  # noqa: E402

from lerobot.policies.common.flow_matching import FlowConvention, make_flow_matching_inputs  # noqa: E402
from lerobot.policies.common.vla_utils import make_att_2d_masks, prepare_attention_masks_4d  # noqa: E402
from lerobot.policies.pi05.modeling_pi05 import compute_layer_complete  # noqa: E402
from lerobot.policies.pi_gemma import _gated_residual, layernorm_forward  # noqa: E402
from transformers.models.gemma import modeling_gemma  # noqa: E402
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS  # noqa: E402

Stream = Literal["vlm", "ae"]
STREAMS: tuple[Stream, ...] = ("vlm", "ae")
KINDS = ("q", "k", "v", "o")
VLM_PATH = "paligemma_with_expert.paligemma.model.language_model.layers.{L}.self_attn.{k}_proj"
AE_PATH = "paligemma_with_expert.gemma_expert.model.layers.{L}.self_attn.{k}_proj"

# ---------------------------------------------------------------------------- module specs


@dataclass(frozen=True)
class ModuleSpec:
    name: str  # e.g. "ae.16.q"
    stream: Stream
    layer: int
    kind: str  # q k v o
    path: str  # submodule path relative to PI05Pytorch

    @property
    def group(self) -> str:
        """CI-input group: q/k/v of one layer read the same normed hidden state, o reads the attention output."""
        return f"{self.stream}.{self.layer:02d}.{'o' if self.kind == 'o' else 'qkv'}"


def parse_layers(spec: str) -> dict[Stream, list[int]]:
    """'ae:12,13,14,16;vlm:3,4,8' → {'ae': [12, 13, 14, 16], 'vlm': [3, 4, 8]}."""
    out: dict[Stream, list[int]] = {"vlm": [], "ae": []}
    for part in filter(None, (p.strip() for p in spec.split(";"))):
        s, _, ls = part.partition(":")
        if s not in out:
            raise ValueError(f"{spec}: stream must be vlm or ae, got {s!r}")
        out[s] = sorted({int(x) for x in ls.split(",")})  # type: ignore[index]
    return out


CONFIGS = {"A": "ae:16", "B": "ae:12,13,14,16;vlm:3,4,8"}


def module_specs(layers: dict[Stream, list[int]], kinds: Iterable[str] = KINDS) -> list[ModuleSpec]:
    specs = []
    for s in STREAMS:
        tmpl = VLM_PATH if s == "vlm" else AE_PATH
        for L in layers[s]:
            for k in kinds:
                specs.append(ModuleSpec(f"{s}.{L:02d}.{k}", s, L, k, tmpl.format(L=L, k=k)))
    return specs


def default_c(kind: str, d_in: int, d_out: int, scale: float = 1.0) -> int:
    """PREREG C rule: q, k get C = rank, v, o get C = 2·rank (paper ratio q,k : v,o = 1 : 2, floored at the rank
    because every target matrix here is numerically full rank, so C < rank cannot be parameter-faithful)."""
    r = min(d_in, d_out)
    mult = 1 if kind in ("q", "k") else 2
    return max(1, int(round(mult * r * scale)))


# ---------------------------------------------------------------------------- component linear


class PiComponentLinear(nn.Module):
    """Drop-in for a bias-free/bias `nn.Linear` of the target. See the module docstring for the arithmetic.

    State set per forward (like `ref.ComponentLinear`): `mode`, `mask` [B, S, C], `delta_mask` [B, S],
    `routing_mask` [B, S] bool or None (False → this position uses the target output).
    """

    def __init__(self, linear: nn.Linear, C: int, spec: ModuleSpec | None = None) -> None:
        super().__init__()
        d_out, d_in = linear.weight.shape
        self.C = C
        self.spec = spec
        self.in_features, self.out_features = d_in, d_out
        # the original weight tensor itself (no copy): target mode then multiplies by the very same tensor, which on
        # GPU also keeps the cuBLAS kernel choice (it can depend on the pointer) and saves a copy of the weights
        self.register_buffer("W_target", linear.weight.detach())
        bias = linear.bias
        self.register_buffer("bias", bias.detach().clone() if bias is not None else None)
        dev = linear.weight.device
        self.V = nn.Parameter(torch.empty(d_in, C, device=dev).normal_(0.0, 1.0 / math.sqrt(d_in)))
        self.U = nn.Parameter(torch.empty(C, d_out, device=dev).normal_(0.0, 1.0 / math.sqrt(C)))
        self.mode: Literal["target", "component"] = "target"
        self.mask: Tensor | None = None
        self.delta_mask: Tensor | None = None
        self.routing_mask: Tensor | None = None
        self.capture = False
        self.last_input: Tensor | None = None

    @property
    def weight(self) -> Tensor:  # modeling code reads `.weight.dtype`
        return self.W_target

    def weight_delta(self) -> Tensor:
        return self.W_target.float() - (self.V @ self.U).T

    def ablation(self, x: Tensor) -> Tensor:
        """(W − W'(m)) x in fp32: Σ_c (1 − m_c) U_c V_cᵀ x + (1 − m_Δ) Δ x, zero where routing is off."""
        assert self.mask is not None and self.delta_mask is not None
        with torch.autocast(x.device.type, enabled=False):
            xf = x.float()
            off = 1.0 - self.mask.float()
            pert = ((xf @ self.V) * off) @ self.U
            pert = pert + (1.0 - self.delta_mask.float()).unsqueeze(-1) * F.linear(xf, self.weight_delta())
            if self.routing_mask is not None:
                pert = pert * self.routing_mask.unsqueeze(-1).to(pert.dtype)
        return pert

    def forward(self, x: Tensor) -> Tensor:
        out = F.linear(x, self.W_target, self.bias)
        if self.mode == "target":
            if self.capture:
                self.last_input = x.detach()
            return out
        return (out.float() - self.ablation(x)).to(out.dtype)


def install(model: nn.Module, specs: list[ModuleSpec], c_of: Callable[[ModuleSpec, int, int], int]) -> dict[str, PiComponentLinear]:
    """Freeze `model` and swap each spec's Linear for a PiComponentLinear (V, U in fp32 on the weight's device)."""
    for p in model.parameters():
        p.requires_grad_(False)
    wrappers: dict[str, PiComponentLinear] = {}
    for sp in specs:
        parent_path, _, attr = sp.path.rpartition(".")
        parent = model.get_submodule(parent_path)
        lin = model.get_submodule(sp.path)
        if not isinstance(lin, nn.Linear):
            raise TypeError(f"{sp.path} is {type(lin).__name__}, not nn.Linear")
        d_out, d_in = lin.weight.shape
        w = PiComponentLinear(lin, c_of(sp, d_in, d_out), sp)
        setattr(parent, attr, w)
        wrappers[sp.name] = w
    return wrappers


def uninstall(model: nn.Module, wrappers: dict[str, PiComponentLinear]) -> None:
    """Put plain nn.Linear (frozen target weights) back."""
    for w in wrappers.values():
        assert w.spec is not None
        parent_path, _, attr = w.spec.path.rpartition(".")
        lin = nn.Linear(w.in_features, w.out_features, bias=w.bias is not None, device=w.W_target.device, dtype=w.W_target.dtype)
        with torch.no_grad():
            lin.weight.copy_(w.W_target)
            if w.bias is not None:
                lin.bias.copy_(w.bias)
        setattr(model.get_submodule(parent_path), attr, lin)


@contextmanager
def component_mode(
    wrappers: dict[str, PiComponentLinear],
    masks: dict[str, Tensor],
    delta_masks: dict[str, Tensor],
    routing: dict[str, Tensor] | None = None,
):
    for n, w in wrappers.items():
        w.mode, w.mask, w.delta_mask = "component", masks[n], delta_masks[n]
        w.routing_mask = None if routing is None else routing[n]
    try:
        yield
    finally:
        for w in wrappers.values():
            w.mode, w.mask, w.delta_mask, w.routing_mask = "target", None, None, None


# ---------------------------------------------------------------------------- joint forward


@dataclass
class JointStack:
    """What a training-style joint forward needs after the embeddings."""

    pg_layers: nn.ModuleList
    ae_layers: nn.ModuleList
    rotary_emb: nn.Module
    ae_norm: nn.Module
    out_proj: nn.Module
    chunk: int
    action_dim: int
    fp32_attention: bool = False
    knowledge_insulation: bool = False

    @classmethod
    def from_pi05(cls, model: nn.Module, action_dim: int) -> JointStack:
        pwe = model.paligemma_with_expert
        return cls(
            pg_layers=pwe.paligemma.model.language_model.layers,
            ae_layers=pwe.gemma_expert.model.layers,
            rotary_emb=pwe.paligemma.model.language_model.rotary_emb,
            ae_norm=pwe.gemma_expert.model.norm,
            out_proj=model.action_out_proj,
            chunk=model.config.chunk_size,
            action_dim=action_dim,
            fp32_attention=bool(pwe.fp32_joint_attention),
            knowledge_insulation=bool(pwe.knowledge_insulation),
        )

    @property
    def depth(self) -> int:
        return len(self.pg_layers)

    def layer(self, L: int, embeds: list[Tensor], att4d: Tensor, pos: Tensor, adarms: Tensor) -> list[Tensor]:
        return compute_layer_complete(
            embeds,
            att4d,
            pos,
            [None, adarms],
            layers=(self.pg_layers[L], self.ae_layers[L]),
            rotary_emb=self.rotary_emb,
            fp32_attention=self.fp32_attention,
            knowledge_insulation=self.knowledge_insulation,
        )

    def head(self, suffix: Tensor, adarms: Tensor) -> Tensor:
        """Expert final norm → last `chunk` tokens → fp32 → action_out_proj → first `action_dim` dims."""
        out, _ = layernorm_forward(self.ae_norm, suffix, adarms)
        out = out[:, -self.chunk :].to(torch.float32)
        return self.out_proj(out)[..., : self.action_dim]

    # ------------------------------------------------------------ expert-only path (no VLM matrix decomposed)
    def prefix_kv(self, L: int, h: Tensor, pos: Tensor) -> tuple[Tensor, Tensor]:
        """VLM layer L's keys (post-RoPE) and values for prefix hidden states h [B, S, D] at positions pos."""
        layer = self.pg_layers[L]
        hn, _ = layernorm_forward(layer.input_layernorm, h, None)
        B, S = hn.shape[:2]
        hd = layer.self_attn.head_dim
        k = layer.self_attn.k_proj(hn).view(B, S, -1, hd).transpose(1, 2)
        v = layer.self_attn.v_proj(hn).view(B, S, -1, hd).transpose(1, 2)
        cos, sin = self.rotary_emb(torch.zeros(B, S, hd, device=k.device, dtype=k.dtype), pos)
        _, k = modeling_gemma.apply_rotary_pos_emb(k, k, cos, sin, unsqueeze_dim=1)
        return k, v

    def expert_layer(
        self, L: int, s: Tensor, k_pre: Tensor, v_pre: Tensor, att4d: Tensor, pos: Tensor, adarms: Tensor
    ) -> tuple[Tensor, Tensor]:
        """The expert half of `compute_layer_complete` with the VLM half's keys/values given (the prefix stream
        does not depend on the suffix). Returns (suffix output, attention weights [B, H, S, P + S])."""
        pg, layer = self.pg_layers[L], self.ae_layers[L]
        h, gate = layernorm_forward(layer.input_layernorm, s, adarms)
        B, S = h.shape[:2]
        hd = layer.self_attn.head_dim
        q = layer.self_attn.q_proj(h).view(B, S, -1, hd).transpose(1, 2)
        k = layer.self_attn.k_proj(h).view(B, S, -1, hd).transpose(1, 2)
        v = layer.self_attn.v_proj(h).view(B, S, -1, hd).transpose(1, 2)
        cos, sin = self.rotary_emb(torch.zeros(B, S, hd, device=q.device, dtype=q.dtype), pos)
        q, k = modeling_gemma.apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)
        att, w = modeling_gemma.eager_attention_forward(
            pg.self_attn, q, torch.cat([k_pre, k], 2), torch.cat([v_pre, v], 2), att4d, pg.self_attn.scaling
        )
        att = att.reshape(B, -1, 1 * 8 * hd)
        if att.dtype != layer.self_attn.o_proj.weight.dtype:
            att = att.to(layer.self_attn.o_proj.weight.dtype)
        out = layer.self_attn.o_proj(att)
        out = _gated_residual(s, out, gate)
        after = out.clone()
        out, gate2 = layernorm_forward(layer.post_attention_layernorm, out, adarms)
        if layer.mlp.up_proj.weight.dtype == torch.bfloat16:
            out = out.to(dtype=torch.bfloat16)
        out = layer.mlp(out)
        return _gated_residual(after, out, gate2), w


@dataclass
class StepCache:
    """Joint-forward state at the input of layer `start` (fixed for every masked forward of a step)."""

    start: int
    embeds: list[Tensor]  # [prefix [B, Sp, Dp], suffix [B, Sa, Da]] at the input of layer `start`
    att4d: Tensor
    pos: Tensor
    adarms: Tensor
    valid: dict[str, Tensor]  # stream → [B, S_stream] bool (prefix pad mask; suffix all True)
    v_target: Tensor | None = None  # [B, chunk, action_dim] fp32

    @property
    def batch(self) -> int:
        return self.embeds[0].shape[0]

    @property
    def device(self) -> torch.device:
        return self.embeds[0].device


@dataclass
class ExpertCache:
    """Expert-only state at the input of layer `start` when no VLM matrix is decomposed: the expert stream's
    hidden state plus, for every layer ≥ start, the VLM keys/values of the valid prefix tokens (compacted,
    padded to P with masked keys). `valid` keeps the StepCache interface (only the 'ae' stream has modules)."""

    start: int
    suffix: Tensor  # [B, 50, Da]
    adarms: Tensor  # [B, Da]
    kv: dict[int, tuple[Tensor, Tensor]]  # L → (K [B, 1, P, hd] post-RoPE, V [B, 1, P, hd])
    att4d: Tensor  # [B, 1, 50, P + 50] additive mask (suffix rows)
    pos: Tensor  # [B, 50] suffix position ids
    valid: dict[str, Tensor]
    seg: Tensor | None = None  # [B, P] segment id of each cached prefix key (anchor analysis), PAD for padding
    v_target: Tensor | None = None

    @property
    def batch(self) -> int:
        return self.suffix.shape[0]

    @property
    def device(self) -> torch.device:
        return self.suffix.device


def expert_cache_from(
    stack: JointStack, cache: StepCache, upto: int | None = None
) -> tuple[ExpertCache, Tensor, Tensor]:
    """StepCache (at `start`) → ExpertCache: runs the joint layers start..depth−2 once more (no grad) to get the
    prefix hidden state of every later layer, takes each layer's VLM K/V over the valid prefix tokens, compacts.
    Returns (cache, prefix valid index [B, P] (−1 = padding), number of valid prefix tokens [B])."""
    depth = stack.depth if upto is None else upto
    Sp = cache.embeds[0].shape[1]
    valid = cache.valid["vlm"]
    n_valid = valid.sum(1)
    P = int(n_valid.max())
    B = valid.shape[0]
    idx = torch.full((B, P), -1, dtype=torch.long, device=valid.device)
    for b in range(B):
        nz = torch.nonzero(valid[b]).flatten()
        idx[b, : len(nz)] = nz
    gather = idx.clamp_min(0)
    kmask = idx >= 0
    kv: dict[int, tuple[Tensor, Tensor]] = {}
    embeds = cache.embeds
    with torch.no_grad():
        for L in range(cache.start, depth):
            k, v = stack.prefix_kv(L, embeds[0], cache.pos[:, :Sp])
            g = gather[:, None, :, None].expand(B, k.shape[1], P, k.shape[-1])
            kv[L] = (torch.gather(k, 2, g), torch.gather(v, 2, g))
            if L < depth - 1:
                embeds = stack.layer(L, embeds, cache.att4d, cache.pos, cache.adarms)
    Sa = cache.embeds[1].shape[1]
    att2d = torch.cat([kmask, torch.ones(B, Sa, dtype=torch.bool, device=kmask.device)], 1)[:, None, :].expand(B, Sa, P + Sa)
    att4d = prepare_attention_masks_4d(att2d).to(cache.att4d.dtype)
    ec = ExpertCache(
        cache.start, cache.embeds[1], cache.adarms, kv, att4d, cache.pos[:, Sp:], {"ae": cache.valid["ae"]}
    )
    return ec, idx, n_valid


@torch.no_grad()
def prepare(
    policy: Any, stack: JointStack, obs: dict[str, Tensor], noise: Tensor, time: Tensor, start: int
) -> StepCache:
    """Embeddings at (x_t, t) exactly as PI05Pytorch.forward builds them, then layers [0, start) once."""
    model = policy.model
    images, img_masks = policy._preprocess_images(obs)
    tokens, masks = obs[OBS_LANGUAGE_TOKENS], obs[OBS_LANGUAGE_ATTENTION_MASK]
    actions = policy.prepare_action(obs)
    x_t, _u_t, model_time = make_flow_matching_inputs(actions, noise, time, convention=FlowConvention.NOISE_AT_ONE)
    prefix_embs, prefix_pad, prefix_att = model.embed_prefix(images, img_masks, tokens, masks)
    suffix_embs, suffix_pad, suffix_att, adarms = model.embed_suffix(x_t, model_time)
    if stack.pg_layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16:
        suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
        prefix_embs = prefix_embs.to(dtype=torch.bfloat16)
    pad = torch.cat([prefix_pad, suffix_pad], dim=1)
    att = torch.cat([prefix_att, suffix_att], dim=1)
    pos = torch.cumsum(pad, dim=1) - 1
    att4d = model._prepare_attention_masks_4d(make_att_2d_masks(pad, att))
    embeds = [prefix_embs, suffix_embs]
    for L in range(start):
        embeds = stack.layer(L, embeds, att4d, pos, adarms)
    return StepCache(start, embeds, att4d, pos, adarms, {"vlm": prefix_pad.bool(), "ae": suffix_pad.bool()})


def run_layers(
    stack: JointStack,
    cache: StepCache,
    wrappers: dict[str, PiComponentLinear],
    masks: dict[str, Tensor] | None = None,
    delta_masks: dict[str, Tensor] | None = None,
    routing: dict[str, Tensor] | None = None,
    use_checkpoint: bool = True,
    attn: dict[int, Tensor] | None = None,
) -> Tensor:
    """Velocity [B, chunk, action_dim] from layer `cache.start` on. masks None → target mode (every wrapper).

    Each layer is one `checkpoint` whose inputs include that layer's mask tensors; the function sets the
    wrappers' state from those inputs, so the backward recompute uses the same masks."""
    by_layer: dict[int, list[str]] = {}
    for n, w in wrappers.items():
        assert w.spec is not None
        by_layer.setdefault(w.spec.layer, []).append(n)
    if isinstance(cache, ExpertCache):
        return _run_expert(stack, cache, wrappers, by_layer, masks, delta_masks, routing, use_checkpoint, attn)

    embeds = cache.embeds
    for L in range(cache.start, stack.depth):
        names = by_layer.get(L, []) if masks is not None else []
        flat: list[Tensor | None] = []
        for n in names:
            flat += [masks[n], delta_masks[n], None if routing is None else routing[n]]  # type: ignore[index]

        def fn(p: Tensor, s: Tensor, *mtensors: Tensor | None, _L: int = L, _names: list[str] = names) -> tuple[Tensor, Tensor]:
            ws = {n: wrappers[n] for n in _names}
            m = {n: mtensors[3 * i] for i, n in enumerate(_names)}
            d = {n: mtensors[3 * i + 1] for i, n in enumerate(_names)}
            r = {n: mtensors[3 * i + 2] for i, n in enumerate(_names)}
            with component_mode(ws, m, d, r if routing is not None else None):  # type: ignore[arg-type]
                out = stack.layer(_L, [p, s], cache.att4d, cache.pos, cache.adarms)
            return out[0], out[1]

        grad_live = torch.is_grad_enabled() and (
            any(t is not None and t.requires_grad for t in flat)
            or embeds[0].requires_grad
            or embeds[1].requires_grad
            or any(wrappers[n].V.requires_grad for n in names)
        )
        if use_checkpoint and grad_live:
            p, s = checkpoint(fn, embeds[0], embeds[1], *flat, use_reentrant=False, preserve_rng_state=False)
        else:
            p, s = fn(embeds[0], embeds[1], *flat)
        embeds = [p, s]
    return stack.head(embeds[1], cache.adarms)


def _run_expert(
    stack: JointStack,
    cache: ExpertCache,
    wrappers: dict[str, PiComponentLinear],
    by_layer: dict[int, list[str]],
    masks: dict[str, Tensor] | None,
    delta_masks: dict[str, Tensor] | None,
    routing: dict[str, Tensor] | None,
    use_checkpoint: bool,
    attn: dict[int, Tensor] | None,
) -> Tensor:
    """`run_layers` for an ExpertCache: expert stream only, prefix keys/values from the cache. `attn` (optional,
    no-grad use) receives each layer's attention weights [B, H, 50, P + 50]."""
    s = cache.suffix
    for L in range(cache.start, stack.depth):
        names = by_layer.get(L, []) if masks is not None else []
        flat: list[Tensor | None] = []
        for n in names:
            flat += [masks[n], delta_masks[n], None if routing is None else routing[n]]  # type: ignore[index]
        k_pre, v_pre = cache.kv[L]

        def fn(x: Tensor, *mtensors: Tensor | None, _L: int = L, _names: list[str] = names, _k=k_pre, _v=v_pre) -> Tensor:
            ws = {n: wrappers[n] for n in _names}
            m = {n: mtensors[3 * i] for i, n in enumerate(_names)}
            d = {n: mtensors[3 * i + 1] for i, n in enumerate(_names)}
            r = {n: mtensors[3 * i + 2] for i, n in enumerate(_names)}
            with component_mode(ws, m, d, r if routing is not None else None):  # type: ignore[arg-type]
                out, w = stack.expert_layer(_L, x, _k, _v, cache.att4d, cache.pos, cache.adarms)
            if attn is not None:
                attn[_L] = w.detach()
            return out

        grad_live = torch.is_grad_enabled() and (
            any(t is not None and t.requires_grad for t in flat) or s.requires_grad or any(wrappers[n].V.requires_grad for n in names)
        )
        if use_checkpoint and grad_live and attn is None:
            s = checkpoint(fn, s, *flat, use_reentrant=False, preserve_rng_state=False)
        else:
            s = fn(s, *flat)
    return stack.head(s, cache.adarms)


@torch.no_grad()
def target_pass(
    stack: JointStack, cache: StepCache, wrappers: dict[str, PiComponentLinear]
) -> tuple[Tensor, dict[str, Tensor]]:
    """Target-mode forward from `cache.start`: (velocity, {module: pre-weight activation})."""
    for w in wrappers.values():
        w.capture = True
    try:
        v = run_layers(stack, cache, wrappers, use_checkpoint=False)
        acts = {n: w.last_input for n, w in wrappers.items()}
    finally:
        for w in wrappers.values():
            w.capture, w.last_input = False, None
    assert all(a is not None for a in acts.values())
    return v, acts  # type: ignore[return-value]


def velocity_divergence(pred: Tensor, target: Tensor, inv_var: Tensor) -> Tensor:
    """D = mean over (batch, chunk, action dim) of (pred − target)² · inv_var[d]."""
    return ((pred.float() - target.float()).pow(2) * inv_var).mean()


# ---------------------------------------------------------------------------- CI transformer


@dataclass
class CIConfig:
    d_model: int = 1024
    n_blocks: int = 4
    n_heads: int = 8
    mlp_hidden: int = 4096
    rope_base: float = 10000.0
    max_len: int = 1024
    leaky_alpha: float = 0.01


class CIAttentionMasked(nn.Module):
    """`ref.CIAttention` + an optional key-padding mask (same parameter names)."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, key_mask: Tensor | None) -> Tensor:
        B, S, _ = x.shape
        q = self.q_proj(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = ref.apply_rope(q, cos, sin), ref.apply_rope(k, cos, sin)
        am = None if key_mask is None else key_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=am, is_causal=False)
        return self.o_proj(out.transpose(1, 2).reshape(B, S, self.n_heads * self.head_dim))


class CIBlockMasked(nn.Module):
    def __init__(self, cfg: CIConfig) -> None:
        super().__init__()
        self.attn = CIAttentionMasked(cfg.d_model, cfg.n_heads)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.mlp_hidden), nn.GELU(), nn.Linear(cfg.mlp_hidden, cfg.d_model)
        )

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, key_mask: Tensor | None) -> Tensor:
        x = x + self.attn(F.rms_norm(x, (x.shape[-1],)), cos, sin, key_mask)
        return x + self.mlp(F.rms_norm(x, (x.shape[-1],)))


class PiCITransformer(nn.Module):
    """Two-stream `global_shared_transformer`. Streams without decomposed modules contribute no positions."""

    def __init__(
        self,
        group_dims: dict[str, int],
        module_groups: dict[str, str],
        c_per_module: dict[str, int],
        cfg: CIConfig,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.streams: list[str] = [s for s in STREAMS if any(g.startswith(s + ".") for g in group_dims)]
        self.groups = {s: sorted(g for g in group_dims if g.startswith(s + ".")) for s in self.streams}
        self.modules_of = {s: sorted(m for m, g in module_groups.items() if g.startswith(s + ".")) for s in self.streams}
        self.module_groups = dict(module_groups)
        self.c_splits = {s: [c_per_module[m] for m in self.modules_of[s]] for s in self.streams}
        self.proj_in = nn.ModuleDict({s: nn.Linear(sum(group_dims[g] for g in self.groups[s]), cfg.d_model) for s in self.streams})
        self.blocks = nn.ModuleList([CIBlockMasked(cfg) for _ in range(cfg.n_blocks)])
        self.proj_out = nn.ModuleDict({s: nn.Linear(cfg.d_model, sum(self.c_splits[s])) for s in self.streams})
        cos, sin = ref.precompute_rope(cfg.max_len, cfg.d_model // cfg.n_heads, cfg.rope_base, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def features(self, acts: dict[str, Tensor]) -> dict[str, Tensor]:
        """{module: pre-weight act} → {stream: RMS-normed concat over that stream's groups}."""
        rep: dict[str, Tensor] = {}
        for m, g in sorted(self.module_groups.items()):
            rep.setdefault(g, acts[m])
        return {
            s: torch.cat([F.rms_norm(rep[g].float(), (rep[g].shape[-1],)) for g in self.groups[s]], dim=-1)
            for s in self.streams
        }

    def forward(
        self, acts: dict[str, Tensor], valid: dict[str, Tensor] | None = None
    ) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, Tensor]]:
        feats = self.features(acts)
        xs = [self.proj_in[s](feats[s]) for s in self.streams]
        lens = [x.shape[1] for x in xs]
        x = torch.cat(xs, dim=1)
        key_mask = None
        if valid is not None:
            key_mask = torch.cat([valid[s] for s in self.streams], dim=1)
        S = x.shape[1]
        if S > self.rope_cos.shape[0]:
            raise ValueError(f"joint length {S} > CI max_len {self.rope_cos.shape[0]}")
        cos, sin = self.rope_cos[:S], self.rope_sin[:S]
        for block in self.blocks:
            x = block(x, cos, sin, key_mask)
        pre: dict[str, Tensor] = {}
        for s, xs_s in zip(self.streams, x.split(lens, dim=1), strict=True):
            logits = self.proj_out[s](xs_s).float()
            pre.update(zip(self.modules_of[s], logits.split(self.c_splits[s], dim=-1), strict=True))
        a = self.cfg.leaky_alpha
        return (
            {n: ref.lower_leaky(v, a) for n, v in pre.items()},
            {n: ref.upper_leaky(v, a) for n, v in pre.items()},
            pre,
        )


def ci_groups(wrappers: dict[str, PiComponentLinear]) -> tuple[dict[str, int], dict[str, str]]:
    group_dims: dict[str, int] = {}
    module_groups: dict[str, str] = {}
    for n, w in wrappers.items():
        assert w.spec is not None
        group_dims[w.spec.group] = w.in_features
        module_groups[n] = w.spec.group
    return group_dims, module_groups


# ---------------------------------------------------------------------------- losses / masks


def importance_minimality_loss(
    ci_upper: dict[str, Tensor], valid: dict[str, Tensor] | None, p: float, eps: float, beta: float
) -> Tensor:
    """`ref.importance_minimality_loss` (world size 1) with sums/means over valid positions only."""
    total = torch.zeros((), device=next(iter(ci_upper.values())).device)
    for n, v in ci_upper.items():
        vals = (v + eps).pow(p)
        if valid is not None:
            m = valid[n].to(vals.dtype).unsqueeze(-1)
            vals = vals * m
            cnt = m.sum().clamp_min(1.0)
        else:
            cnt = torch.tensor(float(math.prod(vals.shape[:-1])), device=vals.device)
        sum_c = vals.sum(dim=tuple(range(vals.ndim - 1)))
        mean_c = sum_c / cnt
        total = total + (mean_c + beta * mean_c * torch.log2(1 + sum_c)).sum()
    return total


def module_valid(cache: StepCache, wrappers: dict[str, PiComponentLinear]) -> dict[str, Tensor]:
    return {n: cache.valid[w.spec.stream] for n, w in wrappers.items()}  # type: ignore[union-attr]


def sample_routing(
    wrappers: dict[str, PiComponentLinear], cache: StepCache
) -> dict[str, Tensor]:
    """Uniform-k-subset routing per joint position, among the modules of that position's stream."""
    out: dict[str, Tensor] = {}
    for s in STREAMS:
        names = [n for n, w in wrappers.items() if w.spec.stream == s]  # type: ignore[union-attr]
        if names:
            out.update(ref.sample_uniform_k_subset_routing(names, tuple(cache.valid[s].shape), cache.valid[s].device))
    return out


def ones_masks(ci: dict[str, Tensor]) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    return {n: torch.ones_like(c) for n, c in ci.items()}, {n: torch.ones_like(c[..., 0]) for n, c in ci.items()}


class PiPersistentPGD(ref.PersistentPGD):
    """`ref.PersistentPGD` with per-module sources [B, S_stream, C+1]; forward = `run_layers` + velocity D."""

    def __init__(
        self,
        wrappers: dict[str, PiComponentLinear],
        seq_len: dict[str, int],
        local_B: int,
        device: torch.device,
        cfg: ref.Config,
    ) -> None:
        self.cfg = cfg
        self.sources, self.m, self.v = {}, {}, {}
        for n, w in wrappers.items():
            shape = (local_B, seq_len[w.spec.stream], w.C + 1)  # type: ignore[union-attr]
            self.sources[n] = torch.rand(shape, device=device).requires_grad_(True)
            self.m[n] = torch.zeros(shape, device=device)
            self.v[n] = torch.zeros(shape, device=device)
        self.t = 0

    def pi_recon_loss(
        self, stack: JointStack, wrappers: dict[str, PiComponentLinear], cache: StepCache, ci_lower: dict[str, Tensor], inv_var: Tensor, use_checkpoint: bool = True
    ) -> Tensor:
        masks, delta_masks = self._masks_from_sources(ci_lower)
        pred = run_layers(stack, cache, wrappers, masks, delta_masks, None, use_checkpoint)
        assert cache.v_target is not None
        return velocity_divergence(pred, cache.v_target, inv_var)

    def pi_warmup(
        self, stack: JointStack, wrappers: dict[str, PiComponentLinear], cache: StepCache, ci_lower: dict[str, Tensor], inv_var: Tensor, lr: float, use_checkpoint: bool = True
    ) -> None:
        ci_det = {n: c.detach() for n, c in ci_lower.items()}  # source grads only; same values as the reference
        for _ in range(self.cfg.ppgd_inner_steps):
            loss = self.pi_recon_loss(stack, wrappers, cache, ci_det, inv_var, use_checkpoint)
            grads = torch.autograd.grad(loss, list(self.sources.values()))
            self._adam_step(dict(zip(self.sources, grads, strict=True)), lr)

    def state_bytes(self) -> int:
        return sum(3 * t.numel() * t.element_size() for t in self.sources.values())


def stochastic_recon_loss(
    stack: JointStack, wrappers: dict[str, PiComponentLinear], cache: StepCache, ci_lower: dict[str, Tensor], inv_var: Tensor, use_checkpoint: bool = True
) -> Tensor:
    masks, delta_masks = ref.sample_continuous_masks(ci_lower)
    routing = sample_routing(wrappers, cache)
    pred = run_layers(stack, cache, wrappers, masks, delta_masks, routing, use_checkpoint)
    assert cache.v_target is not None
    return velocity_divergence(pred, cache.v_target, inv_var)


# ---------------------------------------------------------------------------- eval


def eval_mask_strategies(
    stack: JointStack, wrappers: dict[str, PiComponentLinear], cache: StepCache, ci_lower: dict[str, Tensor], inv_var: Tensor, rounding_threshold: float = 0.0
) -> dict[str, float]:
    """D for the reference's six strategies (`ref.eval_ce_kl_losses`) plus `ones_with_delta` (exactness)."""
    assert cache.v_target is not None
    zeros_d = {n: torch.zeros_like(c[..., 0]) for n, c in ci_lower.items()}
    ones_m, ones_d = ones_masks(ci_lower)
    stoch_m, stoch_d = ref.sample_continuous_masks(ci_lower)
    strategies = {
        "ones_with_delta": (ones_m, ones_d),
        "unmasked": (ones_m, zeros_d),
        "ci_masked": (ci_lower, zeros_d),
        "stoch_masked": (stoch_m, stoch_d),
        "random_masked": ({n: torch.rand_like(c) for n, c in ci_lower.items()}, zeros_d),
        "rounded_masked": ({n: (c > rounding_threshold).to(c.dtype) for n, c in ci_lower.items()}, zeros_d),
        "zero_masked": ({n: torch.zeros_like(c) for n, c in ci_lower.items()}, zeros_d),
    }
    out = {}
    with torch.no_grad():
        for k, (m, d) in strategies.items():
            pred = run_layers(stack, cache, wrappers, m, d, None, use_checkpoint=False)
            out[f"D_{k}"] = velocity_divergence(pred, cache.v_target, inv_var).item()
            if k == "ones_with_delta":
                out["maxabs_ones_with_delta"] = (pred - cache.v_target).abs().max().item()
    return out


def eval_l0(ci_lower: dict[str, Tensor], valid: dict[str, Tensor], threshold: float = 0.0) -> dict[str, float]:
    """Mean number of subcomponents with CI > threshold per valid position, per module and total."""
    out = {}
    for n, c in ci_lower.items():
        vm = valid[n].float()
        out[f"l0/{n}"] = (((c > threshold).float().sum(-1) * vm).sum() / vm.sum().clamp_min(1)).item()
    out["l0/total_vlm_per_pos"] = sum(v for k, v in out.items() if k.startswith("l0/vlm"))
    out["l0/total_ae_per_pos"] = sum(v for k, v in out.items() if k.startswith("l0/ae"))
    return out


def eval_pgd_recon(
    stack: JointStack, wrappers: dict[str, PiComponentLinear], cache: StepCache, ci_lower: dict[str, Tensor], inv_var: Tensor, step_size: float = 0.1, n_steps: int = 20, use_checkpoint: bool = True, read_out: Iterable[int] = ()
) -> dict[str, float]:
    """Fresh PGD (`ref.eval_pgd_recon`): one [1, 1, C+1] source per module shared over batch and positions,
    random init, sign-gradient ascent with `step_size`, clamped to [0, 1]."""
    assert cache.v_target is not None
    ci = {n: c.detach() for n, c in ci_lower.items()}
    sources = {n: torch.rand((1, 1, w.C + 1), device=ci[n].device).requires_grad_(True) for n, w in wrappers.items()}

    def loss_fn() -> Tensor:
        masks, deltas = {}, {}
        for n, c in ci.items():
            s = sources[n].expand(*c.shape[:-1], -1)
            masks[n] = c + (1 - c) * s[..., :-1]
            deltas[n] = s[..., -1]
        pred = run_layers(stack, cache, wrappers, masks, deltas, None, use_checkpoint)
        return velocity_divergence(pred, cache.v_target, inv_var)  # type: ignore[arg-type]

    out: dict[str, float] = {}
    marks = set(read_out)
    with torch.enable_grad():
        for i in range(n_steps):
            loss = loss_fn()
            if i in marks:
                out[f"PGDRecon_{i}step"] = loss.item()
            grads = torch.autograd.grad(loss, list(sources.values()))
            with torch.no_grad():
                for n, g in zip(sources, grads, strict=True):
                    sources[n].add_(step_size * g.sign()).clamp_(0.0, 1.0)
        with torch.no_grad():
            out[f"PGDRecon_{n_steps}step"] = loss_fn().item()
    return out


# ---------------------------------------------------------------------------- data helpers


def per_sample_noise_time(
    episodes: Iterable[int], frames: Iterable[int], shape: tuple[int, int], seed: int, beta_a: float, beta_b: float, scale: float, offset: float
) -> tuple[Tensor, Tensor]:
    """Noise and flow time fixed per (seed, episode, frame): x_1 ~ N(0, I) of `shape`, t = Beta(a, b)·scale + offset
    (π0.5's training time distribution)."""
    import numpy as np

    noises, times = [], []
    for e, f in zip(episodes, frames, strict=True):
        h = int.from_bytes(hashlib.sha256(f"vpd:{seed}:{e}:{f}".encode()).digest()[:8], "little") & (2**63 - 1)
        noises.append(torch.randn(*shape, generator=torch.Generator().manual_seed(h)))
        times.append(float(np.random.default_rng(h).beta(beta_a, beta_b)) * scale + offset)
    return torch.stack(noises), torch.tensor(times, dtype=torch.float32)


def is_eval_episode(ep: int, frac: float = 0.1, seed: int = 0) -> bool:
    """Held-out episode rule: sha256('vpd-holdout:<seed>:<ep>') mod 10_000 < frac · 10_000."""
    h = int.from_bytes(hashlib.sha256(f"vpd-holdout:{seed}:{ep}".encode()).digest()[:8], "little")
    return (h % 10_000) < int(round(frac * 10_000))


@dataclass
class Sizes:
    """Static byte counts for the memory report."""

    model_params: int = 0
    component_params: int = 0
    ci_params: int = 0
    ppgd_state: int = 0
    extra: dict[str, int] = field(default_factory=dict)


def param_bytes(params: Iterable[Tensor]) -> int:
    return sum(p.numel() * p.element_size() for p in params)
