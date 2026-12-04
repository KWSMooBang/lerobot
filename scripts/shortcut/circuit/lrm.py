"""π0.5 local replacement model (LRM) for circuit tracing — phase 0 (no transcoders yet).

`trace_forward` re-implements π0.5 inference (prefix once, then the Euler denoising steps) in plain
PyTorch on the loaded weights and records every value the LRM freezes:

* every RMSNorm's inverse root-mean-square (the only nonlinearity of the norm),
* the adaRMS scale / shift / gate of the action expert at each step (they depend only on t),
* every attention probability tensor P (prefix: Lp×Lp; each step: 50×(Lp+50)),
* every MLP output (the sources that transcoder features + error nodes will replace later).

`lrm_forward` recomputes the same network with all of those frozen. Given the *leaves* (prefix input
embeddings, noise / x_t, MLP outputs) it is an affine function of them, so a target J decomposes exactly:

    J − b_eff = Σ_leaf Σ_pos ⟨leaf, ∂J/∂leaf⟩            (b_eff = J with every leaf set to zero)

Cross-expert edges need no special case: the action queries read the prefix value vectors through the
frozen P, so gradients of an action-side target reach the prefix leaves through W_O^AE · P · W_V^VLM.

Norm linearization (`NormLin`): freezing inv = 1/rms drops the path "a node changes the token's scale".
π0.5 has massive activations (one channel holds most of Σh² of a token), so that path is large. With
`NormLin("massive", k)` the norm keeps the first-order change of inv along the k largest channels of the
site (or all channels, mode "full"):  h·inv(h) ≈ h·inv0 − h0·inv0³·⟨h0_M, (h − h0)_M⟩ / d.
This is still affine in the leaves and equal to the original at the actual leaves, so the
decomposition above stays exact (the constant part moves into b_eff).

All arithmetic is fp32. The layer code mirrors `PiGemmaRMSNorm`, `_gated_residual`, HF Gemma eager attention
and `PI05Pytorch.sample_actions / denoise_step` (Euler, noise at t=1, dt = -1/num_steps).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor
from transformers.models.gemma.modeling_gemma import apply_rotary_pos_emb, repeat_kv

from lerobot.policies.common.vla_utils import make_att_2d_masks, prepare_attention_masks_4d

# (stream, step, layer) -> fn(mlp_out) -> mlp_out ; stream "pre" (step None) or "suf"
MlpEdit = dict[tuple[str, int | None, int], Callable[[Tensor], Tensor]]


@dataclass
class Parts:
    """The modules the tracer reads. Built from a PI05Pytorch with `Parts.from_model`."""

    lm: Any  # PiGemmaModel (prefix, Gemma 2B)
    ae: Any  # PiGemmaModel (action expert)
    action_in_proj: Any
    action_out_proj: Any
    embed_suffix: Callable[[Tensor, Tensor], tuple[Tensor, Tensor, Tensor, Tensor]]
    chunk_size: int
    num_steps: int

    @classmethod
    def from_model(cls, model: Any) -> Parts:
        pwe = model.paligemma_with_expert
        return cls(
            lm=pwe.paligemma.model.language_model,
            ae=pwe.gemma_expert.model,
            action_in_proj=model.action_in_proj,
            action_out_proj=model.action_out_proj,
            embed_suffix=model.embed_suffix,
            chunk_size=model.config.chunk_size,
            num_steps=model.config.num_inference_steps,
        )


@dataclass
class Frozen:
    """Everything one π0.5 forward fixes for the LRM (batch kept, usually B=1)."""

    prefix_embs: Tensor
    prefix_pad: Tensor  # (B, Lp) bool
    pre_mask4d: Tensor
    pre_pos: Tensor
    pre_inv: list[tuple[Tensor, Tensor]] = field(default_factory=list)  # per layer (input, post-attn)
    pre_P: list[Tensor] = field(default_factory=list)
    pre_mlp: list[Tensor] = field(default_factory=list)
    pre_K: list[Tensor] = field(default_factory=list)  # post-RoPE keys (kv heads), orig only
    pre_V: list[Tensor] = field(default_factory=list)
    pre_hin: list[tuple[Tensor, Tensor]] = field(default_factory=list)  # norm inputs (for NormLin)
    pre_out: Tensor | None = None  # prefix residual after the last layer (before final norm)
    # per step k
    times: list[float] = field(default_factory=list)
    dt: float = 0.0
    x: list[Tensor] = field(default_factory=list)  # x_t entering step k (x[0] = noise)
    v: list[Tensor] = field(default_factory=list)
    suf_pos: list[Tensor] = field(default_factory=list)
    suf_mask4d: list[Tensor] = field(default_factory=list)
    suf_inv: list[list[tuple[Tensor, Tensor]]] = field(default_factory=list)
    suf_mod: list[list[tuple[tuple[Tensor, Tensor, Tensor], tuple[Tensor, Tensor, Tensor]]]] = field(
        default_factory=list
    )
    suf_P: list[list[Tensor]] = field(default_factory=list)
    suf_mlp: list[list[Tensor]] = field(default_factory=list)
    suf_final: list[tuple[Tensor, tuple[Tensor, Tensor, Tensor]]] = field(default_factory=list)
    suf_hin: list[list[tuple[Tensor, Tensor]]] = field(default_factory=list)
    suf_hfin: list[Tensor] = field(default_factory=list)

    @property
    def action(self) -> Tensor:
        """x after the last recorded Euler step (the padded action chunk)."""
        return self.x[-1]


# --------------------------------------------------------------------------------------------- helpers


def _inv_rms(x: Tensor, eps: float) -> Tensor:
    var = torch.mean(torch.square(x.float()), dim=-1, keepdim=True)
    return torch.rsqrt(var + eps)


@dataclass(frozen=True)
class NormLin:
    """How the LRM treats RMSNorm's 1/rms. "frozen" (standard), "massive" (first-order along the k
    channels with the largest Σ_tokens h0² at that site), "full" (first-order along every channel)."""

    mode: str = "frozen"
    k: int = 1

    def channels(self, h0: Tensor) -> Tensor | None:
        if self.mode == "frozen":
            return None
        if self.mode == "full":
            return torch.arange(h0.shape[-1], device=h0.device)
        if self.mode == "massive":
            return torch.topk(h0.square().sum(dim=tuple(range(h0.ndim - 1))), self.k).indices
        raise ValueError(self.mode)


FROZEN = NormLin()


def _scaled(h: Tensor, inv0: Tensor, h0: Tensor, nl: NormLin) -> Tensor:
    """Linearized h · inv(h) around h0 (inv0 = inv(h0))."""
    ch = nl.channels(h0)
    if ch is None:
        return h * inv0
    dot = (h0[..., ch] * (h - h0)[..., ch]).sum(-1, keepdim=True)
    return h * inv0 - h0 * inv0.pow(3) * dot / h.shape[-1]


def _lnorm_plain(ln: Any, h: Tensor, inv0: Tensor, h0: Tensor, nl: NormLin) -> Tensor:
    return _scaled(h, inv0, h0, nl) * (1.0 + ln.weight.float())


def _lnorm_ada(h: Tensor, inv0: Tensor, h0: Tensor, nl: NormLin, mod: tuple[Tensor, Tensor, Tensor]) -> Tensor:
    scale, shift, _gate = mod
    return _scaled(h, inv0, h0, nl) * (1 + scale) + shift


def _norm_plain(ln: Any, x: Tensor, inv: Tensor) -> Tensor:
    return x * inv * (1.0 + ln.weight.float())


def _norm_ada(x: Tensor, inv: Tensor, mod: tuple[Tensor, Tensor, Tensor]) -> Tensor:
    scale, shift, _gate = mod
    return x * inv * (1 + scale) + shift


def _modulation(ln: Any, cond: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    m = ln.dense(cond)
    if m.ndim == 2:
        m = m.unsqueeze(1)
    scale, shift, gate = m.chunk(3, dim=-1)
    return scale.float(), shift.float(), gate.float()


def _heads(proj: Any, h: Tensor, head_dim: int) -> Tensor:
    b, n, _ = h.shape
    return proj(h).view(b, n, -1, head_dim).transpose(1, 2)


def _merge(o: Tensor) -> Tensor:
    b, _h, n, _d = o.shape
    return o.transpose(1, 2).reshape(b, n, -1)


def prefix_masks(prefix_pad: Tensor, prefix_att: Tensor) -> tuple[Tensor, Tensor]:
    m2 = make_att_2d_masks(prefix_pad, prefix_att)
    return prepare_attention_masks_4d(m2), torch.cumsum(prefix_pad, dim=1) - 1


def suffix_masks(prefix_pad: Tensor, suf_pad: Tensor, suf_att: Tensor) -> tuple[Tensor, Tensor]:
    b, ls = suf_pad.shape
    lp = prefix_pad.shape[1]
    pre2d = prefix_pad[:, None, :].expand(b, ls, lp)
    suf2d = make_att_2d_masks(suf_pad, suf_att)
    full = torch.cat([pre2d, suf2d], dim=2)
    pos = torch.sum(prefix_pad, dim=-1)[:, None] + torch.cumsum(suf_pad, dim=1) - 1
    return prepare_attention_masks_4d(full), pos


def step_times(num_steps: int) -> tuple[list[float], float]:
    dt = -1.0 / num_steps
    return [1.0 + k * dt for k in range(num_steps)], dt


# --------------------------------------------------------------------------------------------- original


@torch.no_grad()
def trace_prefix(parts: Parts, fz: Frozen, edit: MlpEdit | None = None) -> None:
    """Original (nonlinear) prefix forward; fills the prefix fields of `fz`."""
    lm = parts.lm
    h = fz.prefix_embs.float()
    cos, sin = lm.rotary_emb(h, fz.pre_pos)
    for i, layer in enumerate(lm.layers):
        att = layer.self_attn
        inv1, h1 = _inv_rms(h, layer.input_layernorm.eps), h
        x = _norm_plain(layer.input_layernorm, h, inv1)
        q = _heads(att.q_proj, x, att.head_dim)
        k = _heads(att.k_proj, x, att.head_dim)
        v = _heads(att.v_proj, x, att.head_dim)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        kr, vr = repeat_kv(k, att.num_key_value_groups), repeat_kv(v, att.num_key_value_groups)
        s = torch.matmul(q, kr.transpose(2, 3)) * att.scaling + fz.pre_mask4d
        p = torch.softmax(s, dim=-1, dtype=torch.float32)
        h = h + att.o_proj(_merge(torch.matmul(p, vr)))
        inv2, h2 = _inv_rms(h, layer.post_attention_layernorm.eps), h
        y = layer.mlp(_norm_plain(layer.post_attention_layernorm, h, inv2))
        if edit and ("pre", None, i) in edit:
            y = edit[("pre", None, i)](y)
        h = h + y
        fz.pre_inv.append((inv1, inv2))
        fz.pre_hin.append((h1, h2))
        fz.pre_P.append(p)
        fz.pre_mlp.append(y)
        fz.pre_K.append(k)
        fz.pre_V.append(v)
    fz.pre_out = h


@torch.no_grad()
def trace_step(parts: Parts, fz: Frozen, k: int, x_t: Tensor, edit: MlpEdit | None = None) -> Tensor:
    """Original denoising step k from x_t; appends step k's frozen values to `fz` and returns v."""
    ae = parts.ae
    b = x_t.shape[0]
    t = torch.full((b,), fz.times[k], dtype=torch.float32, device=x_t.device)
    suf_embs, suf_pad, suf_att, cond = parts.embed_suffix(x_t, t)
    mask4d, pos = suffix_masks(fz.prefix_pad, suf_pad, suf_att)
    h = suf_embs.float()
    cos, sin = ae.rotary_emb(h, pos)
    invs, mods, ps, ys, hins = [], [], [], [], []
    for i, layer in enumerate(ae.layers):
        att = layer.self_attn
        m1 = _modulation(layer.input_layernorm, cond)
        inv1, h1 = _inv_rms(h, layer.input_layernorm.eps), h
        xx = _norm_ada(h, inv1, m1)
        q = _heads(att.q_proj, xx, att.head_dim)
        kk = _heads(att.k_proj, xx, att.head_dim)
        vv = _heads(att.v_proj, xx, att.head_dim)
        q, kk = apply_rotary_pos_emb(q, kk, cos, sin)
        kall = torch.cat([fz.pre_K[i], kk], dim=2)
        vall = torch.cat([fz.pre_V[i], vv], dim=2)
        kr, vr = repeat_kv(kall, att.num_key_value_groups), repeat_kv(vall, att.num_key_value_groups)
        s = torch.matmul(q, kr.transpose(2, 3)) * att.scaling + mask4d
        p = torch.softmax(s, dim=-1, dtype=torch.float32)
        h = h + att.o_proj(_merge(torch.matmul(p, vr))) * m1[2]
        m2 = _modulation(layer.post_attention_layernorm, cond)
        inv2, h2 = _inv_rms(h, layer.post_attention_layernorm.eps), h
        y = layer.mlp(_norm_ada(h, inv2, m2))
        if edit and ("suf", k, i) in edit:
            y = edit[("suf", k, i)](y)
        h = h + y * m2[2]
        invs.append((inv1, inv2))
        hins.append((h1, h2))
        mods.append((m1, m2))
        ps.append(p)
        ys.append(y)
    mf = _modulation(ae.norm, cond)
    invf = _inv_rms(h, ae.norm.eps)
    out = _norm_ada(h, invf, mf)[:, -parts.chunk_size :]
    v = parts.action_out_proj(out.float())
    fz.suf_pos.append(pos)
    fz.suf_mask4d.append(mask4d)
    fz.suf_inv.append(invs)
    fz.suf_mod.append(mods)
    fz.suf_P.append(ps)
    fz.suf_mlp.append(ys)
    fz.suf_final.append((invf, mf))
    fz.suf_hin.append(hins)
    fz.suf_hfin.append(h)
    fz.v.append(v)
    return v


def trace_forward(
    parts: Parts,
    prefix_embs: Tensor,
    prefix_pad: Tensor,
    prefix_att: Tensor,
    noise: Tensor,
    edit: MlpEdit | None = None,
    steps: int | None = None,
) -> Frozen:
    """Full original inference (prefix + `steps` Euler steps, default all) with every frozen value recorded."""
    mask4d, pos = prefix_masks(prefix_pad, prefix_att)
    fz = Frozen(prefix_embs=prefix_embs.float(), prefix_pad=prefix_pad, pre_mask4d=mask4d, pre_pos=pos)
    fz.times, fz.dt = step_times(parts.num_steps)
    trace_prefix(parts, fz, edit)
    x = noise.float()
    for k in range(parts.num_steps if steps is None else steps):
        fz.x.append(x)
        v = trace_step(parts, fz, k, x, edit)
        x = x + fz.dt * v
    fz.x.append(x)  # x[num_steps] = the action chunk
    return fz


@torch.no_grad()
def step_from(parts: Parts, fz: Frozen, k: int, x_t: Tensor, edit: MlpEdit | None = None) -> Tensor:
    """v at step k from a given x_t, with a fresh prefix pass under `edit` (for ablations of the original)."""
    g = Frozen(
        prefix_embs=fz.prefix_embs, prefix_pad=fz.prefix_pad, pre_mask4d=fz.pre_mask4d, pre_pos=fz.pre_pos
    )
    g.times, g.dt = fz.times, fz.dt
    trace_prefix(parts, g, edit)
    return trace_step(parts, g, k, x_t, edit)


# --------------------------------------------------------------------------------------------- LRM


@dataclass
class Leaves:
    """Sources of the LRM. Set `requires_grad` on them to get attributions."""

    prefix_in: Tensor
    pre_mlp: list[Tensor]
    x_in: Tensor  # noise (unrolled) or x_{t_k} (single step)
    suf_mlp: dict[int, list[Tensor]]  # step -> per-layer MLP outputs

    @classmethod
    def actual(cls, fz: Frozen, steps: list[int], x_in: Tensor) -> Leaves:
        return cls(
            prefix_in=fz.prefix_embs.clone(),
            pre_mlp=[y.clone() for y in fz.pre_mlp],
            x_in=x_in.clone(),
            suf_mlp={k: [y.clone() for y in fz.suf_mlp[k]] for k in steps},
        )

    def zeros_like(self) -> Leaves:
        return Leaves(
            prefix_in=torch.zeros_like(self.prefix_in),
            pre_mlp=[torch.zeros_like(y) for y in self.pre_mlp],
            x_in=torch.zeros_like(self.x_in),
            suf_mlp={k: [torch.zeros_like(y) for y in ys] for k, ys in self.suf_mlp.items()},
        )

    def tensors(self) -> list[Tensor]:
        out = [self.prefix_in, *self.pre_mlp, self.x_in]
        for k in sorted(self.suf_mlp):
            out += self.suf_mlp[k]
        return out

    def requires_grad_(self) -> Leaves:
        for t in self.tensors():
            t.requires_grad_(True)
        return self


def lrm_prefix_values(
    parts: Parts, fz: Frozen, lv: Leaves, live: bool = False, nl: NormLin = FROZEN
) -> list[Tensor]:
    """Frozen prefix stream; returns the value vectors (kv heads) of every layer, linear in the leaves.
    live=True: the MLPs are computed (on frozen norms) and the leaves are added to their outputs, so the
    gradient at a leaf is the *total* effect of that MLP output (through later MLPs too)."""
    h = lv.prefix_in
    vals = []
    for i, layer in enumerate(parts.lm.layers):
        att = layer.self_attn
        inv1, inv2 = fz.pre_inv[i]
        h1, h2 = fz.pre_hin[i]
        x = _lnorm_plain(layer.input_layernorm, h, inv1, h1, nl)
        v = _heads(att.v_proj, x, att.head_dim)
        vals.append(v)
        vr = repeat_kv(v, att.num_key_value_groups)
        h = h + att.o_proj(_merge(torch.matmul(fz.pre_P[i], vr)))
        if live:
            h = h + layer.mlp(_lnorm_plain(layer.post_attention_layernorm, h, inv2, h2, nl)) + lv.pre_mlp[i]
        else:
            h = h + lv.pre_mlp[i]  # MLP output is a leaf (its input path is cut: transcoder/error later)
    return vals


def lrm_step(
    parts: Parts,
    fz: Frozen,
    k: int,
    x_t: Tensor,
    pre_vals: list[Tensor],
    mlp: list[Tensor],
    live: bool = False,
    nl: NormLin = FROZEN,
) -> Tensor:
    h = parts.action_in_proj(x_t).float()
    for i, layer in enumerate(parts.ae.layers):
        att = layer.self_attn
        (inv1, inv2), (m1, m2) = fz.suf_inv[k][i], fz.suf_mod[k][i]
        h1, h2 = fz.suf_hin[k][i]
        xx = _lnorm_ada(h, inv1, h1, nl, m1)
        vv = _heads(att.v_proj, xx, att.head_dim)
        vall = repeat_kv(torch.cat([pre_vals[i], vv], dim=2), att.num_key_value_groups)
        h = h + att.o_proj(_merge(torch.matmul(fz.suf_P[k][i], vall))) * m1[2]
        y = layer.mlp(_lnorm_ada(h, inv2, h2, nl, m2)) + mlp[i] if live else mlp[i]
        h = h + y * m2[2]
    invf, mf = fz.suf_final[k]
    return parts.action_out_proj(_lnorm_ada(h, invf, fz.suf_hfin[k], nl, mf)[:, -parts.chunk_size :])


def lrm_forward(
    parts: Parts, fz: Frozen, lv: Leaves, steps: list[int], live: bool = False, nl: NormLin = FROZEN
) -> dict[int, Tensor]:
    """LRM over `steps`. One step: x_in = x_{t_k}. Consecutive steps from 0: x_in = noise and the Euler
    update chains them (linear). Returns {step: v} and, under key -1, the x after the last step."""
    pre_vals = lrm_prefix_values(parts, fz, lv, live, nl)
    out: dict[int, Tensor] = {}
    x = lv.x_in
    for k in steps:
        v = lrm_step(parts, fz, k, x, pre_vals, lv.suf_mlp[k], live, nl)
        out[k] = v
        x = x + fz.dt * v
    out[-1] = x
    return out


def attribute(
    parts: Parts,
    fz: Frozen,
    steps: list[int],
    x_in: Tensor,
    target: Callable[[dict[int, Tensor]], Tensor],
    nl: NormLin = FROZEN,
) -> dict[str, Any]:
    """Exact decomposition of target(LRM) into per-leaf, per-position contributions + b_eff."""
    lv = Leaves.actual(fz, steps, x_in).requires_grad_()
    out = lrm_forward(parts, fz, lv, steps, nl=nl)
    j = target(out)
    j.backward()
    with torch.no_grad():
        b_eff = target(lrm_forward(parts, fz, lv.zeros_like(), steps, nl=nl))

    def contrib(t: Tensor) -> Tensor:
        if t.grad is None:  # not on any path to the target (e.g. the prefix layer-17 MLP output)
            return torch.zeros(t.shape[:-1], device=t.device)
        return (t.detach() * t.grad).sum(-1)  # (B, positions)

    res = {
        "J": j.detach(),
        "b_eff": b_eff,
        "prefix_in": contrib(lv.prefix_in),
        "pre_mlp": torch.stack([contrib(y) for y in lv.pre_mlp], 1),  # (B, L, Lp)
        "x_in": contrib(lv.x_in),
        "suf_mlp": {k: torch.stack([contrib(y) for y in ys], 1) for k, ys in lv.suf_mlp.items()},  # (B,L,50)
        "outputs": {k: v.detach() for k, v in out.items()},
    }
    total = res["prefix_in"].sum() + res["pre_mlp"].sum() + res["x_in"].sum()
    total = total + sum(s.sum() for s in res["suf_mlp"].values())
    res["sum_A"] = total
    return res


def total_effects(
    parts: Parts, fz: Frozen, k: int, target: Callable[[dict[int, Tensor]], Tensor], nl: NormLin = FROZEN
) -> tuple[Tensor, Tensor]:
    """Frozen attention + norms, live MLPs: per-position ⟨y, ∂J/∂y⟩ of every MLP output (prefix (B,L,Lp),
    step-k suffix (B,L,50)), i.e. the first-order total effect of scaling that output. Isolates what
    freezing attention / norms costs, apart from the MLP cut of the LRM."""
    lv = Leaves(
        prefix_in=fz.prefix_embs.clone(),
        pre_mlp=[torch.zeros_like(y, requires_grad=True) for y in fz.pre_mlp],
        x_in=fz.x[k].clone(),
        suf_mlp={k: [torch.zeros_like(y, requires_grad=True) for y in fz.suf_mlp[k]]},
    )
    out = lrm_forward(parts, fz, lv, [k], live=True, nl=nl)
    target(out).backward()

    def te(d: Tensor, y: Tensor) -> Tensor:
        return torch.zeros(y.shape[:-1], device=y.device) if d.grad is None else (y * d.grad).sum(-1)

    pre = torch.stack([te(d, y) for d, y in zip(lv.pre_mlp, fz.pre_mlp, strict=True)], 1)
    suf = torch.stack([te(d, y) for d, y in zip(lv.suf_mlp[k], fz.suf_mlp[k], strict=True)], 1)
    return pre, suf
