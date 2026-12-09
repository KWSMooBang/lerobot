"""Per-layer TopK transcoder for π0.5 circuit tracing (phase 1).

A transcoder predicts an MLP's output from that MLP's input (the normed residual x̃):

    z = TopK( W_enc · u(x̃, t) + b_enc ),     TC(x̃, t) = W_decᵀ z + b_dec
    u(x̃, t) = ((x̃ − μ) / σ) ⊙ (1 + γ(t)) + β(t)       (FiLM only on the action expert, zero-init)

μ, σ are fixed per-channel input statistics (the normed residual still carries the massive channel; this
only conditions the optimization: for a fixed t the pre-activation stays affine in x̃, as the LRM needs).

Loss: variance-normalized MSE  E‖y − ŷ‖² / Σ_j Var(y_j)  (DifFRACT), plus AuxK on dead latents.

skip=True (skip transcoder, Paulo et al. 2025): ŷ += W_skip · (x̃ − μ)/σ, a dense linear term (zero-init) that
takes the MLP's linear part so the sparse features spend their capacity on the rest. Code that rebuilds ŷ from
`decode` alone (lrm_tc, graph_a) then puts the skip term into the error; use `skip_out` to add it.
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
    skip: bool = False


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
        if cfg.film:
            self.film = nn.Sequential(nn.Linear(cfg.t_dim, 256), nn.SiLU(), nn.Linear(256, 2 * cfg.d_in))
            nn.init.zeros_(self.film[2].weight)
            nn.init.zeros_(self.film[2].bias)

    @torch.no_grad()
    def init_stats(self, x: Tensor, y: Tensor) -> None:
        x, y = x.float(), y.float()
        self.x_mu.copy_(x.mean(0))
        self.x_sd.copy_(x.std(0).clamp_min(1e-4))
        self.y_var.copy_(y.var(0).sum())
        self.b_dec.copy_(y.mean(0))

    def pre_acts(self, x: Tensor, t: Tensor | None = None) -> Tensor:
        u = (x.float() - self.x_mu) / self.x_sd
        if self.cfg.film:
            assert t is not None
            gb = self.film(time_embedding(t, self.cfg.t_dim))
            gam, bet = gb.chunk(2, dim=-1)
            u = u * (1 + gam) + bet
        return u @ self.W_enc.T + self.b_enc

    def encode(self, x: Tensor, t: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        pre = self.pre_acts(x, t)
        vals, idx = pre.topk(self.cfg.k, dim=-1)
        return torch.relu(vals), idx, pre

    def decode(self, vals: Tensor, idx: Tensor, bias: bool = True) -> Tensor:
        z = torch.zeros(vals.shape[0], self.cfg.n_feat, device=vals.device, dtype=vals.dtype)
        z.scatter_(1, idx, vals)
        out = z @ self.W_dec
        return out + self.b_dec if bias else out

    def skip_out(self, x: Tensor) -> Tensor | float:
        if not self.cfg.skip:
            return 0.0
        return ((x.float() - self.x_mu) / self.x_sd) @ self.W_skip.T

    def forward(self, x: Tensor, t: Tensor | None = None) -> Tensor:
        vals, idx, _ = self.encode(x, t)
        return self.decode(vals, idx) + self.skip_out(x)

    def loss(self, x: Tensor, y: Tensor, t: Tensor | None = None) -> tuple[Tensor, dict[str, float]]:
        y = y.float()
        vals, idx, pre = self.encode(x, t)
        y_hat = self.decode(vals, idx) + self.skip_out(x)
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
            e_hat = self.decode(torch.relu(av), ai, bias=False)
            aux = (err.detach() - e_hat).pow(2).sum(-1).mean() / self.y_var
            loss = loss + self.cfg.aux_alpha * aux
        return loss, {"nmse": float(nmse), "aux": float(aux), "dead_frac": n_dead / self.cfg.n_feat}

    @torch.no_grad()
    def evaluate(self, x: Tensor, y: Tensor, t: Tensor | None = None, bs: int = 8192) -> dict[str, Tensor]:
        """Per-token squared error and squared norm of y − mean (for grouped nMSE)."""
        se, l0 = [], []
        for i in range(0, x.shape[0], bs):
            xb, yb = x[i : i + bs].cuda(), y[i : i + bs].cuda().float()
            tb = None if t is None else t[i : i + bs].cuda()
            vals, idx, _ = self.encode(xb, tb)
            se.append((yb - self.decode(vals, idx) - self.skip_out(xb)).pow(2).sum(-1).cpu())
            l0.append((vals > 0).sum(-1).cpu())
        return {"se": torch.cat(se), "l0": torch.cat(l0)}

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
