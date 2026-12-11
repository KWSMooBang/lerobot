"""Cross-layer transcoder (CLT) over a window of VLM layers (T083).

Features read the MLP input of their own layer and write to the MLP outputs of that layer and every later
layer in the window (Anthropic's CLT, with TopK instead of JumpReLU):

    a_i = TopK( W_enc[i] · (x_i − μ_i)/σ_i + b_enc[i] )                      i = 0..n−1 (window layers)
    ŷ_j = Σ_{i ≤ j} W_dec[i][j − i]ᵀ a_i + b_dec[j]

Cross-layer decoders start at zero, so the untrained model is a set of per-layer transcoders. Loss: mean over
the window of the variance-normalized MSE E‖y_j − ŷ_j‖² / Σ Var(y_j), plus AuxK on each layer's dead latents
(aux reconstructs that layer's own residual through its own-layer decoder).

Applied layer by layer (`encode` at layer i, `decode` at layer j from the codes of layers ≤ j), so a forward
hook can replace the window's MLPs in order inside the real model.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn.functional import embedding_bag


@dataclass
class CLTConfig:
    layers: list[int] = field(default_factory=list)
    d: int = 2048
    n_feat: int = 32768  # per layer
    k: int = 64  # per layer and token
    k_aux: int = 512
    aux_alpha: float = 1 / 32
    dead_tokens: int = 2_000_000


class CLT(nn.Module):
    def __init__(self, cfg: CLTConfig, seed: int = 0):
        super().__init__()
        self.cfg = cfg
        n, F, d = len(cfg.layers), cfg.n_feat, cfg.d
        g = torch.Generator().manual_seed(seed)
        self.W_enc = nn.Parameter(torch.randn(n, F, d, generator=g) / math.sqrt(d))
        self.b_enc = nn.Parameter(torch.zeros(n, F))
        dec = []
        for i in range(n):
            w = torch.zeros(n - i, F, d)
            w[0] = torch.randn(F, d, generator=g) / math.sqrt(F) * 0.1  # own layer as in Transcoder
            dec.append(nn.Parameter(w))
        self.W_dec = nn.ParameterList(dec)
        self.b_dec = nn.Parameter(torch.zeros(n, d))
        self.register_buffer("x_mu", torch.zeros(n, d))
        self.register_buffer("x_sd", torch.ones(n, d))
        self.register_buffer("y_var", torch.ones(n))
        self.register_buffer("since_fired", torch.zeros(n, F, dtype=torch.long))

    @property
    def n(self) -> int:
        return len(self.cfg.layers)

    @torch.no_grad()
    def init_stats(self, xs: list[Tensor], ys: list[Tensor]) -> None:
        dev = self.x_mu.device
        for i, (x, y) in enumerate(zip(xs, ys, strict=True)):  # one layer at a time on the device
            x, y = x.to(dev).float(), y.to(dev).float()
            self.x_mu[i] = x.mean(0)
            self.x_sd[i] = x.std(0).clamp_min(1e-4)
            self.y_var[i] = y.var(0).sum()
            self.b_dec[i] = y.mean(0)

    def pre_acts(self, i: int, x: Tensor) -> Tensor:
        return ((x.float() - self.x_mu[i]) / self.x_sd[i]) @ self.W_enc[i].T + self.b_enc[i]

    def encode(self, i: int, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        pre = self.pre_acts(i, x)
        vals, idx = pre.topk(self.cfg.k, dim=-1)
        return torch.relu(vals), idx, pre

    def decode(self, j: int, codes: list[tuple[Tensor, Tensor]], bias: bool = True) -> Tensor:
        """ŷ_j from the codes (vals, idx) of window layers 0..j (codes[i] for i ≤ j)."""
        out = sum(embedding_bag(codes[i][1], self.W_dec[i][j - i], per_sample_weights=codes[i][0], mode="sum")
                  for i in range(j + 1))
        return out + self.b_dec[j] if bias else out

    def loss(self, xs: list[Tensor], ys: list[Tensor]) -> tuple[Tensor, dict[str, float]]:
        codes, pres = [], []
        for i in range(self.n):
            v, ix, pre = self.encode(i, xs[i])
            codes.append((v, ix))
            pres.append(pre)
        total = torch.zeros((), device=xs[0].device)
        mets: dict[str, float] = {}
        for j in range(self.n):
            err = ys[j].float() - self.decode(j, codes)
            nmse = err.pow(2).sum(-1).mean() / self.y_var[j]
            total = total + nmse / self.n
            mets[f"nmse{j}"] = float(nmse.detach())
            v, ix = codes[j]
            with torch.no_grad():
                fired = torch.zeros(self.cfg.n_feat, dtype=torch.bool, device=v.device)
                fired[ix[v > 0]] = True
                self.since_fired[j] += v.shape[0]
                self.since_fired[j][fired] = 0
                dead = self.since_fired[j] > self.cfg.dead_tokens
            n_dead = int(dead.sum())
            mets[f"dead{j}"] = n_dead / self.cfg.n_feat
            if n_dead > 0:
                ka = min(self.cfg.k_aux, n_dead)
                av, ai = pres[j].masked_fill(~dead[None], -torch.inf).topk(ka, dim=-1)
                e_hat = embedding_bag(ai, self.W_dec[j][0], per_sample_weights=torch.relu(av), mode="sum")
                aux = (err.detach() - e_hat).pow(2).sum(-1).mean() / self.y_var[j]
                total = total + self.cfg.aux_alpha * aux / self.n
        return total, mets

    @torch.no_grad()
    def evaluate(self, xs: list[Tensor], ys: list[Tensor], bs: int = 4096) -> dict[str, list[Tensor]]:
        """Per-token squared error of every window layer (teacher-forced: real inputs at every layer), the same
        without the cross-layer terms (own-layer decoder only: se_own), and L0 per layer."""
        dev = self.W_enc.device
        se: list[list[Tensor]] = [[] for _ in range(self.n)]
        se_own: list[list[Tensor]] = [[] for _ in range(self.n)]
        l0: list[list[Tensor]] = [[] for _ in range(self.n)]
        for s in range(0, xs[0].shape[0], bs):
            codes = [self.encode(i, xs[i][s : s + bs].to(dev))[:2] for i in range(self.n)]
            for j in range(self.n):
                yb = ys[j][s : s + bs].to(dev).float()
                se[j].append((yb - self.decode(j, codes)).pow(2).sum(-1).cpu())
                own = embedding_bag(codes[j][1], self.W_dec[j][0], per_sample_weights=codes[j][0], mode="sum")
                se_own[j].append((yb - own - self.b_dec[j]).pow(2).sum(-1).cpu())
                l0[j].append((codes[j][0] > 0).sum(-1).cpu())
        cat = lambda v: [torch.cat(t) for t in v]  # noqa: E731
        return {"se": cat(se), "se_own": cat(se_own), "l0": cat(l0)}

    @torch.no_grad()
    def cross_share(self) -> list[float]:
        """Per source layer: share of decoder mass (Σ‖w‖²) that writes to later layers."""
        out = []
        for i in range(self.n):
            m = self.W_dec[i].pow(2).sum(dim=(1, 2))
            out.append(float(m[1:].sum() / m.sum()))
        return out

    def save(self, out: Path, extra: dict | None = None) -> None:
        out.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), out / "clt.pt")
        (out / "config.json").write_text(json.dumps({"cfg": asdict(self.cfg), **(extra or {})}, indent=1))

    @classmethod
    def load(cls, out: Path, device: str = "cpu") -> CLT:
        cfg = CLTConfig(**json.loads((out / "config.json").read_text())["cfg"])
        m = cls(cfg)
        m.load_state_dict(torch.load(out / "clt.pt", map_location=device))
        return m.to(device)
