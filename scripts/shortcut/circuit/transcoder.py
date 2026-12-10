"""Per-layer TopK transcoder for π0.5 circuit tracing (phase 1).

A transcoder predicts an MLP's output from that MLP's input (the normed residual x̃):

    z = TopK( W_enc · u(x̃, t) + b_enc ),     TC(x̃, t) = W_decᵀ z + b_dec
    u(x̃, t) = ((x̃ − μ) / σ) ⊙ (1 + γ(t)) + β(t)       (FiLM only on the action expert, zero-init)

μ, σ are fixed per-channel input statistics (the normed residual still carries the massive channel; this
only conditions the optimization: for a fixed t the pre-activation stays affine in x̃, as the LRM needs).

Optional per-position centring (`n_pos` > 0, VLM prefix only): μ becomes μ + δx[p] and the output gets a fixed
offset b_dec + δy[p], where δ[p] are the training means at prefix position p (image patch, text slot) minus the
global mean. The position means are then given for free and the features only code deviations from them;
for a fixed position everything stays affine. Callers must pass `pos` (prefix position of each token).

Optional skip connection (`skip`, T070): ŷ += W_skip · (x̃ − μ)/σ, a linear map from the (centred, scaled) input
learned with the features (skip transcoder). The linear part needs no features; graphs treat it as a linear edge.

SAE (`sae`, T079): the same model trained to reconstruct the MLP output from itself (x = y); graphs then read
its features off the real MLP output, so edges into them pass through the MLP's own Jacobian.

Loss: variance-normalized MSE  E‖y − ŷ‖² / Σ_j Var(y_j)  (DifFRACT), plus AuxK on dead latents.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor, nn


@dataclass
class TCConfig:
    d_in: int
    d_out: int
    n_feat: int
    k: int = 64
    film: bool = False
    t_dim: int = 64
    k_aux: int = 512
    aux_alpha: float = 1 / 32
    dead_tokens: int = 2_000_000  # a latent is dead if it did not fire for this many training tokens
    n_pos: int = 0  # > 0: per-position centring of input and output (prefix positions 0..n_pos-1)
    skip: bool = False  # linear skip connection from the normalised input to the output
    sae: bool = False  # T079: a TopK SAE on the MLP *output* (callers pass y as the input); same code otherwise


def time_embedding(t: Tensor, dim: int) -> Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = t.float()[:, None] * 1000.0 * freqs[None]
    return torch.cat([a.sin(), a.cos()], dim=-1)


class Transcoder(nn.Module):
    def __init__(self, cfg: TCConfig, seed: int = 0):
        super().__init__()
        self.cfg = cfg
        g = torch.Generator().manual_seed(seed)
        w = torch.randn(cfg.n_feat, cfg.d_in, generator=g) / math.sqrt(cfg.d_in)
        self.W_enc = nn.Parameter(w)
        self.b_enc = nn.Parameter(torch.zeros(cfg.n_feat))
        self.W_dec = nn.Parameter(torch.randn(cfg.n_feat, cfg.d_out, generator=g) / math.sqrt(cfg.n_feat) * 0.1)
        self.b_dec = nn.Parameter(torch.zeros(cfg.d_out))
        self.register_buffer("x_mu", torch.zeros(cfg.d_in))
        self.register_buffer("x_sd", torch.ones(cfg.d_in))
        self.register_buffer("y_var", torch.ones(()))  # Σ_j Var(y_j) of the training data
        self.register_buffer("since_fired", torch.zeros(cfg.n_feat, dtype=torch.long))
        if cfg.skip:
            self.W_skip = nn.Parameter(torch.zeros(cfg.d_out, cfg.d_in))
        if cfg.n_pos:
            self.register_buffer("pos_dx", torch.zeros(cfg.n_pos, cfg.d_in))
            self.register_buffer("pos_dy", torch.zeros(cfg.n_pos, cfg.d_out))
        if cfg.film:
            self.film = nn.Sequential(nn.Linear(cfg.t_dim, 256), nn.SiLU(), nn.Linear(256, 2 * cfg.d_in))
            nn.init.zeros_(self.film[2].weight)
            nn.init.zeros_(self.film[2].bias)

    @torch.no_grad()
    def init_stats(self, x: Tensor, y: Tensor, pos: Tensor | None = None) -> None:
        x, y = x.float(), y.float()
        self.x_mu.copy_(x.mean(0))
        self.y_var.copy_(y.var(0).sum())  # global variance in both modes, so nMSE stays comparable
        self.b_dec.copy_(y.mean(0))
        if self.cfg.n_pos:
            assert pos is not None
            p = pos.long()
            cnt = torch.zeros(self.cfg.n_pos, device=x.device).index_add_(0, p, torch.ones_like(p, dtype=torch.float))
            seen = (cnt > 0)[:, None]
            mx = torch.zeros_like(self.pos_dx).index_add_(0, p, x) / cnt.clamp_min(1)[:, None]
            my = torch.zeros_like(self.pos_dy).index_add_(0, p, y) / cnt.clamp_min(1)[:, None]
            self.pos_dx.copy_(torch.where(seen, mx - self.x_mu, 0.0))
            self.pos_dy.copy_(torch.where(seen, my - self.b_dec, 0.0))
            x = x - self.pos_dx[p]
        self.x_sd.copy_(x.std(0).clamp_min(1e-4))

    def _pos(self, pos: Tensor | None) -> Tensor:
        assert pos is not None, "this transcoder is position-centred: pass the prefix position of each token"
        return pos.long()

    def pos_offset(self, pos: Tensor) -> Tensor:
        """Fixed output offset b_dec + δy[p] (the per-position mean prediction)."""
        return self.b_dec + self.pos_dy[self._pos(pos)] if self.cfg.n_pos else self.b_dec.expand(len(pos), -1)

    def norm_in(self, x: Tensor, pos: Tensor | None = None) -> Tensor:
        mu = self.x_mu + self.pos_dx[self._pos(pos)] if self.cfg.n_pos else self.x_mu
        return (x.float() - mu) / self.x_sd

    def skip_out(self, x: Tensor, pos: Tensor | None = None) -> Tensor | float:
        """The skip connection's contribution (0 without skip)."""
        return self.norm_in(x, pos) @ self.W_skip.T if self.cfg.skip else 0.0

    def pre_acts(self, x: Tensor, t: Tensor | None = None, pos: Tensor | None = None) -> Tensor:
        u = self.norm_in(x, pos)
        if self.cfg.film:
            assert t is not None
            gb = self.film(time_embedding(t, self.cfg.t_dim))
            gam, bet = gb.chunk(2, dim=-1)
            u = u * (1 + gam) + bet
        return u @ self.W_enc.T + self.b_enc

    def encode(self, x: Tensor, t: Tensor | None = None, pos: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        pre = self.pre_acts(x, t, pos)
        vals, idx = pre.topk(self.cfg.k, dim=-1)
        return torch.relu(vals), idx, pre

    def decode(self, vals: Tensor, idx: Tensor, bias: bool = True, pos: Tensor | None = None) -> Tensor:
        z = torch.zeros(vals.shape[0], self.cfg.n_feat, device=vals.device, dtype=vals.dtype)
        z.scatter_(1, idx, vals)
        out = z @ self.W_dec
        if not bias:
            return out
        return out + (self.b_dec + self.pos_dy[self._pos(pos)] if self.cfg.n_pos else self.b_dec)

    def _decode_sparse(self, vals: Tensor, idx: Tensor) -> Tensor:
        """Σ_k vals[:, k] · W_dec[idx[:, k]] without the dense (N, n_feat) code (training: saves memory)."""
        return torch.nn.functional.embedding_bag(idx, self.W_dec, per_sample_weights=vals.to(self.W_dec.dtype),
                                                 mode="sum")

    def forward(self, x: Tensor, t: Tensor | None = None, pos: Tensor | None = None) -> Tensor:
        vals, idx, _ = self.encode(x, t, pos)
        return self.decode(vals, idx, pos=pos) + self.skip_out(x, pos)

    def loss(self, x: Tensor, y: Tensor, t: Tensor | None = None,
             pos: Tensor | None = None) -> tuple[Tensor, dict[str, float]]:
        y = y.float()
        vals, idx, pre = self.encode(x, t, pos)
        off = self.b_dec + self.pos_dy[self._pos(pos)] if self.cfg.n_pos else self.b_dec
        y_hat = self._decode_sparse(vals, idx) + off + self.skip_out(x, pos)
        err = y - y_hat
        nmse = err.pow(2).sum(-1).mean() / self.y_var
        with torch.no_grad():
            fired = torch.zeros(self.cfg.n_feat, dtype=torch.bool, device=x.device)
            fired[idx[vals > 0]] = True
            self.since_fired += x.shape[0]
            self.since_fired[fired] = 0
            dead = self.since_fired > self.cfg.dead_tokens
        loss = nmse
        aux = torch.zeros((), device=x.device)
        n_dead = int(dead.sum())
        if n_dead > 0:
            ka = min(self.cfg.k_aux, n_dead)
            pa = pre.masked_fill(~dead[None], -torch.inf)
            av, ai = pa.topk(ka, dim=-1)
            e_hat = self._decode_sparse(torch.relu(av), ai)
            aux = (err.detach() - e_hat).pow(2).sum(-1).mean() / self.y_var
            loss = loss + self.cfg.aux_alpha * aux
        return loss, {"nmse": float(nmse), "aux": float(aux), "dead_frac": n_dead / self.cfg.n_feat}

    @torch.no_grad()
    def evaluate(self, x: Tensor, y: Tensor, t: Tensor | None = None, bs: int = 8192,
                 pos: Tensor | None = None) -> dict[str, Tensor]:
        """Per-token squared error (and, with pos, that of the per-position mean alone: se_pos; with skip, the
        squared norm of the skip contribution: skip2)."""
        se, l0, sp, sk = [], [], [], []
        dev = self.W_enc.device
        for i in range(0, x.shape[0], bs):
            xb, yb = x[i : i + bs].to(dev), y[i : i + bs].to(dev).float()
            tb = None if t is None else t[i : i + bs].to(dev)
            pb = None if pos is None else pos[i : i + bs].to(dev)
            vals, idx, _ = self.encode(xb, tb, pb)
            so = self.skip_out(xb, pb)
            se.append((yb - self.decode(vals, idx, pos=pb) - so).pow(2).sum(-1).cpu())
            if self.cfg.skip:
                sk.append(so.pow(2).sum(-1).cpu())
            l0.append((vals > 0).sum(-1).cpu())
            if pb is not None and self.cfg.n_pos:
                sp.append((yb - self.pos_offset(pb)).pow(2).sum(-1).cpu())
        out = {"se": torch.cat(se), "l0": torch.cat(l0)}
        if sp:
            out["se_pos"] = torch.cat(sp)
        if sk:
            out["skip2"] = torch.cat(sk)
        return out

    def save(self, out: Path, extra: dict | None = None) -> None:
        out.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), out / "tc.pt")
        (out / "config.json").write_text(json.dumps({"cfg": asdict(self.cfg), **(extra or {})}, indent=1))

    @classmethod
    def load(cls, out: Path, device: str = "cpu") -> Transcoder:
        cfg = TCConfig(**json.loads((out / "config.json").read_text())["cfg"])
        m = cls(cfg)
        m.load_state_dict(torch.load(out / "tc.pt", map_location=device))
        return m.to(device)
