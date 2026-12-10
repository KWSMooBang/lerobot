"""π0.5 LRM with transcoders (phase 2): every MLP (VLM 0–16, action expert 0–17) is replaced by

    y = Σ_i a_i · W_dec[i] + b_dec + ε,      a_i = pre_i(x̃) for the frozen active set (TopK ∧ ReLU of the
                                              actual forward), 0 elsewhere;  ε = y_actual − TC(x̃_actual)

Transcoders may live on another GPU than the model (fp32 π0.5 ≈ 13 GB + 35 transcoders ≈ 11.5 GB exceed one
24 GB card): feature tensors (active ids, masks, scales) sit with the transcoders, x̃ and the decoded output
cross devices (autograd follows).

The active set and ε are frozen from the actual forward, so the feature activations are *linear* in x̃
(the encoder pre-activation), and the whole model (attention P frozen, norms per `NormLin`) stays affine in
the leaves: prefix input embeddings, x_t, and the error nodes ε. Feature nodes are intermediate.

`scale` multipliers (ones, requires_grad) on every feature activation give, by one backward pass,
TE_v = a_v · ∂J/∂a_v: the first-order effect on J of removing feature v (through every downstream feature,
attention V path and norm) — the quantity the intervention check compares with the original π0.5.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from transformers.models.gemma.modeling_gemma import repeat_kv

from lrm import (
    FROZEN,
    Frozen,
    NormLin,
    Parts,
    _heads,
    _lnorm_ada,
    _lnorm_plain,
    _merge,
    _norm_ada,
    _norm_plain,
)
from transcoder import Transcoder

N_PRE_TC = 17  # prefix layer 17's MLP output never reaches the action expert


def load_transcoders(root: Path, device: str = "cuda") -> tuple[dict[int, Transcoder], dict[int, Transcoder]]:
    pre = {L: Transcoder.load(root / f"pg{L:02d}", device).eval() for L in range(N_PRE_TC)}
    suf = {L: Transcoder.load(root / f"ae{L:02d}", device).eval() for L in range(18)}
    for m in [*pre.values(), *suf.values()]:
        m.requires_grad_(False)
    return pre, suf


@dataclass
class TCFrozen:
    """Active sets and error nodes of one observation (prefix) and the analysed steps (suffix)."""

    pre_idx: dict[int, Tensor] = field(default_factory=dict)  # (B, Lp, k) feature ids
    pre_on: dict[int, Tensor] = field(default_factory=dict)  # (B, Lp, k) bool: active (ReLU > 0, valid pos)
    pre_act: dict[int, Tensor] = field(default_factory=dict)  # (B, Lp, k) actual activations
    pre_err: dict[int, Tensor] = field(default_factory=dict)  # (B, Lp, d)
    suf_idx: dict[tuple[int, int], Tensor] = field(default_factory=dict)  # (step, layer) -> (B, 50, k)
    suf_on: dict[tuple[int, int], Tensor] = field(default_factory=dict)
    suf_act: dict[tuple[int, int], Tensor] = field(default_factory=dict)
    suf_err: dict[tuple[int, int], Tensor] = field(default_factory=dict)


def _t_vec(fz: Frozen, k: int, n: int, device: Any) -> Tensor:
    return torch.full((n,), fz.times[k], dtype=torch.float32, device=device)


@torch.no_grad()
def freeze_tc(parts: Parts, fz: Frozen, pre: dict[int, Transcoder], suf: dict[int, Transcoder], steps: list[int]) -> TCFrozen:
    tf = TCFrozen()
    valid = fz.prefix_pad  # (B, Lp)
    for L, tc in pre.items():
        ln = parts.lm.layers[L].post_attention_layernorm
        x = _norm_plain(ln, fz.pre_hin[L][1], fz.pre_inv[L][1])  # (B, Lp, d)
        b, n, d = x.shape
        dev = tc.W_enc.device
        x_enc = fz.pre_mlp[L] if tc.cfg.sae else x  # SAE (T079): features read off the real MLP output
        vals, idx, _ = tc.encode(x_enc.reshape(-1, d).to(dev))
        on = (vals > 0).reshape(b, n, -1) & valid[..., None].to(dev)  # padded positions: no feature nodes
        vals = vals * on.reshape(b * n, -1)
        y_hat = tc.decode(vals, idx).reshape(b, n, d).to(x.device)
        if tc.cfg.skip:  # skip transcoder (T077): the error is what neither features nor the skip map carry
            assert not tc.cfg.n_pos
            y_hat = y_hat + tc.skip_out(x.reshape(-1, d).to(dev)).reshape(b, n, d).to(x.device)
        tf.pre_idx[L] = idx.reshape(b, n, -1)
        tf.pre_on[L] = on
        tf.pre_act[L] = vals.reshape(b, n, -1)
        tf.pre_err[L] = fz.pre_mlp[L] - y_hat
    for k in steps:
        for L, tc in suf.items():
            _, m2 = fz.suf_mod[k][L]
            x = _norm_ada(fz.suf_hin[k][L][1], fz.suf_inv[k][L][1], m2)
            b, n, d = x.shape
            dev = tc.W_enc.device
            vals, idx, _ = tc.encode(x.reshape(-1, d).to(dev), _t_vec(fz, k, b * n, dev))
            y_hat = tc.decode(vals, idx).reshape(b, n, d).to(x.device)
            if tc.cfg.skip:
                y_hat = y_hat + tc.skip_out(x.reshape(-1, d).to(dev)).reshape(b, n, d).to(x.device)
            tf.suf_idx[(k, L)] = idx.reshape(b, n, -1)
            tf.suf_on[(k, L)] = (vals > 0).reshape(b, n, -1)
            tf.suf_act[(k, L)] = vals.reshape(b, n, -1)
            tf.suf_err[(k, L)] = fz.suf_mlp[k][L] - y_hat
    return tf


def _tc_out(tc: Transcoder, x: Tensor, idx: Tensor, on: Tensor, scale: Tensor, err: Tensor, t: Tensor | None) -> Tensor:
    """Frozen-active-set transcoder output (+ error), linear in x."""
    b, n, d = x.shape
    dev = tc.W_enc.device
    pre = tc.pre_acts(x.reshape(-1, d).to(dev), t).reshape(b, n, -1)
    a = torch.gather(pre, -1, idx) * on * scale  # (B, n, k)
    z = torch.zeros(b * n, tc.cfg.n_feat, device=dev, dtype=a.dtype)
    z = z.scatter(1, idx.reshape(b * n, -1), a.reshape(b * n, -1))
    return (z @ tc.W_dec + tc.b_dec).reshape(b, n, -1).to(x.device) + err


@dataclass
class TCLeaves:
    prefix_in: Tensor
    x_in: Tensor
    pre_err: dict[int, Tensor]
    suf_err: dict[int, Tensor]  # layer -> (B, 50, d) for the analysed step
    pre_scale: dict[int, Tensor]
    suf_scale: dict[int, Tensor]

    @classmethod
    def actual(cls, fz: Frozen, tf: TCFrozen, k: int, grad: bool = True) -> TCLeaves:
        lv = cls(
            prefix_in=fz.prefix_embs.clone(),
            x_in=fz.x[k].clone(),
            pre_err={L: e.clone() for L, e in tf.pre_err.items()},
            suf_err={L: tf.suf_err[(k, L)].clone() for L in range(18)},
            pre_scale={L: torch.ones_like(a) for L, a in tf.pre_act.items()},
            suf_scale={L: torch.ones_like(tf.suf_act[(k, L)]) for L in range(18)},
        )
        if grad:
            for t in lv.tensors():
                t.requires_grad_(True)
        return lv

    def zeros_like(self) -> TCLeaves:
        z = lambda d: {k: torch.zeros_like(v) for k, v in d.items()}  # noqa: E731
        return TCLeaves(torch.zeros_like(self.prefix_in), torch.zeros_like(self.x_in), z(self.pre_err),
                        z(self.suf_err), {k: v.detach() for k, v in self.pre_scale.items()},
                        {k: v.detach() for k, v in self.suf_scale.items()})

    def tensors(self) -> list[Tensor]:
        return [self.prefix_in, self.x_in, *self.pre_err.values(), *self.suf_err.values(),
                *self.pre_scale.values(), *self.suf_scale.values()]


def lrm_tc_step(
    parts: Parts, fz: Frozen, tf: TCFrozen, pre: dict[int, Transcoder], suf: dict[int, Transcoder], k: int,
    lv: TCLeaves, nl: NormLin = FROZEN,
) -> Tensor:
    """v_k of the transcoder LRM (prefix + step k)."""
    h = lv.prefix_in
    vals = []
    for i, layer in enumerate(parts.lm.layers):
        att = layer.self_attn
        inv1, inv2 = fz.pre_inv[i]
        h1, h2 = fz.pre_hin[i]
        x = _lnorm_plain(layer.input_layernorm, h, inv1, h1, nl)
        v = _heads(att.v_proj, x, att.head_dim)
        vals.append(v)
        h = h + att.o_proj(_merge(torch.matmul(fz.pre_P[i], repeat_kv(v, att.num_key_value_groups))))
        if i in pre:
            xt = _lnorm_plain(layer.post_attention_layernorm, h, inv2, h2, nl)
            h = h + _tc_out(pre[i], xt, tf.pre_idx[i], tf.pre_on[i], lv.pre_scale[i], lv.pre_err[i], None)
        else:
            h = h + fz.pre_mlp[i]  # layer 17: unused by the action expert
    h = parts.action_in_proj(lv.x_in).float()
    for i, layer in enumerate(parts.ae.layers):
        att = layer.self_attn
        (inv1, inv2), (m1, m2) = fz.suf_inv[k][i], fz.suf_mod[k][i]
        h1, h2 = fz.suf_hin[k][i]
        xx = _lnorm_ada(h, inv1, h1, nl, m1)
        vv = _heads(att.v_proj, xx, att.head_dim)
        vall = repeat_kv(torch.cat([vals[i], vv], dim=2), att.num_key_value_groups)
        h = h + att.o_proj(_merge(torch.matmul(fz.suf_P[k][i], vall))) * m1[2]
        xt = _lnorm_ada(h, inv2, h2, nl, m2)
        b, n, _ = xt.shape
        y = _tc_out(suf[i], xt, tf.suf_idx[(k, i)], tf.suf_on[(k, i)], lv.suf_scale[i], lv.suf_err[i],
                    _t_vec(fz, k, b * n, suf[i].W_enc.device))
        h = h + y * m2[2]
    invf, mf = fz.suf_final[k]
    return parts.action_out_proj(_lnorm_ada(h, invf, fz.suf_hfin[k], nl, mf)[:, -parts.chunk_size :])


def attribute_tc(
    parts: Parts, fz: Frozen, tf: TCFrozen, pre: dict[int, Transcoder], suf: dict[int, Transcoder], k: int,
    target: Any, nl: NormLin = FROZEN,
) -> dict[str, Any]:
    """One backward: total effects of every feature (scale grads), error node and input contributions."""
    lv = TCLeaves.actual(fz, tf, k)
    v = lrm_tc_step(parts, fz, tf, pre, suf, k, lv, nl)
    j = target(v)
    j.backward()
    with torch.no_grad():
        b_eff = target(lrm_tc_step(parts, fz, tf, pre, suf, k, lv.zeros_like(), nl))

    def c(t: Tensor) -> Tensor:
        return torch.zeros(t.shape[:-1], device=t.device) if t.grad is None else (t.detach() * t.grad).sum(-1)

    def g(t: Tensor) -> Tensor:  # scale grad = a · ∂J/∂a
        return torch.zeros_like(t) if t.grad is None else t.grad.detach()

    return {
        "J": float(j),
        "b_eff": float(b_eff),
        "v": v.detach(),
        "in_prefix": c(lv.prefix_in),
        "in_x": c(lv.x_in),
        "err_pre": {L: c(e) for L, e in lv.pre_err.items()},
        "err_suf": {L: c(e) for L, e in lv.suf_err.items()},
        "te_pre": {L: g(s) for L, s in lv.pre_scale.items()},  # (B, Lp, k)
        "te_suf": {L: g(s) for L, s in lv.suf_scale.items()},  # (B, 50, k)
    }
