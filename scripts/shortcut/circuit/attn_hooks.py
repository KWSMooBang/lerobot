"""T108 (VLA-eval follow-up of Exp (1)): the action expert's attention over the prefix, per policy call × denoising
step × expert layer, and the "mass-match" intervention (SC_ATTN, attached by common.load_policy after SC_GUIDE).

Log (every call, every denoising step, every expert layer; mean over heads and action rows):
  m_cam2 · m_cam1 · m_instr · m_state · m_textrest · m_suffix   attention mass on the region's columns (sum = 1)
  H_w      mean over heads × rows of the entropy of the within-wrist distribution (wrist weights / m_cam2), / log 256
  H_wbar   entropy of the head × row averaged within-wrist distribution, / log 256
  t_w · p_w · t_a · p_a   mass on the target / partner tokens of the wrist / agentview image: Σ_j a_j c_j over the
           camera's 256 tokens, c_j = the fraction of token j's patch covered by the object (MuJoCo segmentation of
           the call's observation, run_eval SC_VIS "tok"); c itself is kept per call (pixel share = mean c)
  mm_T · mm_err   (mass-match only) the wrist mass ko_wall would give at this layer (mean) and the largest
           |realised − target| wrist mass over heads × rows
  renorm_w mean over heads × rows of m_w / (m_w + m_suffix): the wrist mass a keep-wrist-only read gives at these
           queries (= ko_wall's, if the queries were the same)
  ts_w · ps_w · ts_a · ps_a   per head × row share of the camera's own mass on the target / partner tokens
           (Σ_j a_j c_j / Σ_j a_j over that camera), then the mean: invariant to a renormalisation (NaN without mass)
Official pi05_libero takes no state (prompt <bos> + instruction + "\n"): m_state is 0 and m_textrest = <bos> + "\n".
The weights read are the ones the layer used (forward hook on the expert's self_attn: eager attention returns them),
so under SC_GUIDE keep_only the masked columns read 0.

"mass_match": "wall" (no SC_GUIDE): every expert layer, every denoising step, every call: the wrist (cam2) columns'
logits get + β per (sample, head, action row), β = log(Z_rest / Z_suffix) with Z = Σ exp(logit) over a column set and
rest = every column but the wrist. Then the wrist mass equals Z_w / (Z_w + Z_suffix) = the mass ko_wall (expert reads
the wrist only) gives it from the same logits, the within-wrist distribution is unchanged, and agentview / text /
suffix keep their mutual ratios (they share 1 − that mass). Nothing is removed.

SC_ATTN='{"log": "<dir>", "mass_match": null | "wall"}'; run_eval fills CALL_STATE before each call and calls
end_episode(init, result) after each episode → <dir>/attn_i<init>.npz.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

N_LAYERS = 18
N_TOK = 256
METRICS = ("m_cam2", "m_cam1", "m_instr", "m_state", "m_textrest", "m_suffix", "H_w", "H_wbar",
           "t_w", "p_w", "t_a", "p_a", "mm_T", "mm_err", "renorm_w", "ts_w", "ps_w", "ts_a", "ps_a")
MI = {m: i for i, m in enumerate(METRICS)}
REG = ("cam2", "cam1", "instr", "state", "textrest")
COV = ("t_w", "p_w", "t_a", "p_a")
CALL_STATE: dict[str, Any] = {}  # run_eval: init, step, ever_closed, ever_grasped, grasped, tok {obj@cam: (256,)}
_ST: dict[str, Any] = {}


def attach_attn(policy: Any, spec: dict[str, Any]) -> dict[str, Any]:
    import sys

    from transformers.models.gemma.modeling_gemma import apply_rotary_pos_emb

    from common import load_tokenizer

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kvmask"))
    from ko_hooks import region_masks

    model = policy.model
    expert = model.paligemma_with_expert.gemma_expert.model.layers
    assert len(expert) == N_LAYERS
    tk = load_tokenizer()
    mm = spec.get("mass_match")
    assert mm in (None, "wall"), mm
    assert not (mm and os.environ.get("SC_GUIDE")), "mass_match replaces the method: no SC_GUIDE with it"
    log_dir = Path(spec["log"])
    log_dir.mkdir(parents=True, exist_ok=True)
    chunk = model.config.chunk_size
    st: dict[str, Any] = {"calls": [], "cur": None, "k": 0, "n_steps": None}
    _ST.update(st=st, log_dir=log_dir, spec=spec)
    orig_embed, orig_denoise = model.embed_prefix, model.denoise_step  # SC_GUIDE's wrappers, if attached

    def embed_wrapped(images: Any, img_masks: Any, tokens: Any, masks: Any, *a: Any, **kw: Any) -> Any:
        out = orig_embed(images, img_masks, tokens, masks, *a, **kw)
        pad = out[1].bool()
        reg = region_masks(tk, tokens, masks, out[1])
        st["reg"] = {r: reg[r] & pad for r in ("cam1", "cam2", "instr", "state", "textrest")}
        assert int(pad.shape[0]) == 1, "batch 1 (run_eval single-env)"
        cov = {r: (st["reg"][r][0].float().sum().item()) for r in st["reg"]}
        assert cov["cam2"] == N_TOK and cov["cam1"] == N_TOK, cov
        st["P"] = pad.shape[1]
        st["k"] = 0
        tok = CALL_STATE.get("tok") or {}
        dev = pad.device

        def col(name: str, cam: str) -> Any:  # (P,) coverage of the object's tokens in that camera's block
            c = torch.zeros(st["P"], device=dev)
            v = tok.get(f"{name}@{cam}")
            if v is not None:
                c[st["reg"]["cam1" if cam == "agentview" else "cam2"][0]] = torch.as_tensor(v, device=dev).float()
            return c

        st["cov"] = {"t_w": col("target", "wrist"), "p_w": col("partner", "wrist"),
                     "t_a": col("target", "agentview"), "p_a": col("partner", "agentview")}
        st["R"] = torch.stack([st["reg"][r][0].float() for r in REG]).T  # (P, 5) region indicator columns
        st["C"] = torch.stack([st["cov"][c] for c in COV]).T  # (P, 4) object coverage columns
        _flush(st)
        st["cur"] = {"rec": torch.full((16, N_LAYERS, len(METRICS)), float("nan"), device=dev),
                     "meta": {k: CALL_STATE.get(k) for k in ("init", "step", "ever_closed", "ever_grasped", "grasped")},
                     "pix": {k: float(v.sum().item()) / N_TOK for k, v in st["cov"].items()}}
        st["calls"].append(st["cur"])
        return out

    def denoise_wrapped(*a: Any, **kw: Any) -> Any:
        st["cache"] = kw.get("past_key_values")  # the prefix cache (π0.5 calls denoise_step with keywords)
        assert st["cache"] is not None, "denoise_step(prefix_pad_masks=..., past_key_values=..., ...) expected"
        out = orig_denoise(*a, **kw)
        st["k"] += 1
        return out

    def fwd_hook(L: int) -> Any:
        def hook(_m: Any, _args: tuple, _kw: dict, out: Any) -> None:
            """all metrics on the GPU into the call's (step, layer, metric) tensor: no host sync per layer"""
            w = out[1]
            assert w is not None, "expert attention weights not returned (eager expected)"
            k, P = st["k"], st["P"]
            w = w.float()[..., -chunk:, :]  # (B, H, rows, P + S): action rows
            wp = w[..., :P]
            reg = wp @ st["R"]  # (B, H, rows, 5): mass per region
            cov = wp @ st["C"]  # (B, H, rows, 4): Σ_j a_j c_j per object × camera
            msuf = w[..., P:].sum(-1)  # (B, H, rows)
            mw, ma = reg[..., 0], reg[..., 1]
            ww = wp[..., st["reg"]["cam2"][0]]  # (B, H, rows, 256)
            pw = ww / mw[..., None].clamp(min=1e-30)
            hw = (-(pw * pw.clamp(min=1e-30).log()).sum(-1)).mean() / math.log(N_TOK)
            pbar = pw.mean((1, 2))
            hwbar = (-(pbar * pbar.clamp(min=1e-30).log()).sum(-1)).mean() / math.log(N_TOK)
            nan = torch.tensor(float("nan"), device=w.device)

            def share(num: Any, den: Any) -> Any:  # per head × row share of the camera's mass, NaN without mass
                return torch.where(den.min() > 0, (num / den.clamp(min=1e-30)).mean(), nan)

            v = {"H_w": hw, "H_wbar": hwbar, "m_suffix": msuf.mean(),
                 "renorm_w": (mw / (mw + msuf).clamp(min=1e-30)).mean(),
                 "ts_w": share(cov[..., 0], mw), "ps_w": share(cov[..., 1], mw),
                 "ts_a": share(cov[..., 2], ma), "ps_a": share(cov[..., 3], ma)}
            for i, r in enumerate(REG):
                v[f"m_{r}"] = reg[..., i].mean()
            for i, c in enumerate(COV):
                v[c] = cov[..., i].mean()
            if mm:
                v["mm_T"] = st["mmT"][L].mean()
                v["mm_err"] = (mw - st["mmT"][L]).abs().max()
            row = st["cur"]["rec"][k, L]
            for m, x in v.items():
                row[MI[m]] = x

        return hook

    def mm_hook(L: int) -> Any:
        def hook(m: Any, args: tuple, kwargs: dict) -> Any:
            hs = args[0] if args else kwargs["hidden_states"]
            q = m.q_proj(hs).view(*hs.shape[:-1], -1, m.head_dim).transpose(1, 2)
            kk = m.k_proj(hs).view(*hs.shape[:-1], -1, m.head_dim).transpose(1, 2)
            cos, sin = kwargs["position_embeddings"]
            q, kk = apply_rotary_pos_emb(q, kk, cos, sin)
            keys = torch.cat([st["cache"].layers[L].keys, kk], 2).float()
            keys = keys.repeat_interleave(q.shape[1] // keys.shape[1], 1)
            am = kwargs["attention_mask"]
            logits = (q.float() @ keys.transpose(-1, -2)) * m.scaling + am.float()  # (B, H, S, P + S)
            P = st["P"]
            neg = torch.finfo(torch.float32).min
            wcol = st["reg"]["cam2"][:, None, None, :]
            lw = logits[..., :P].masked_fill(~wcol, neg).logsumexp(-1)  # (B, H, S)
            ls = logits[..., P:].logsumexp(-1)
            lall = logits.logsumexp(-1)
            lrest = lall + torch.log1p(-torch.exp(lw - lall).clamp(max=1 - 1e-7))
            beta = lrest - ls
            T = torch.sigmoid(lw - ls)  # Z_w / (Z_w + Z_s): ko_wall's wrist mass from these logits
            st["mmT"][L] = T[..., -chunk:]  # (B, H, rows)
            new = am.float().expand(am.shape[0], q.shape[1], am.shape[-2], am.shape[-1]).clone()
            new[..., :P] = new[..., :P] + wcol.float() * beta[..., None]
            kwargs["attention_mask"] = new  # float32: the eager scores (bf16) are promoted, softmax in float32
            return args, kwargs

        return hook

    handles = [expert[L].self_attn.register_forward_hook(fwd_hook(L), with_kwargs=True) for L in range(N_LAYERS)]
    if mm:
        st["mmT"] = {}
        handles += [expert[L].self_attn.register_forward_pre_hook(mm_hook(L), with_kwargs=True)
                    for L in range(N_LAYERS)]
    model.embed_prefix = embed_wrapped
    model.denoise_step = denoise_wrapped
    st["handles"] = handles
    return {"attn": spec}


def _flush(st: dict[str, Any]) -> None:
    """the last call's GPU record → numpy (one host sync per call)"""
    cur = st.get("cur")
    if cur is not None and torch.is_tensor(cur["rec"]):
        cur["rec"] = cur["rec"].float().cpu().numpy()


def end_episode(init: int, result: dict[str, Any]) -> None:
    """Write this episode's calls → <log>/attn_i<init>.npz and start a new episode."""
    st = _ST.get("st")
    if st is None:
        return
    _flush(st)
    calls = st["calls"]
    n_steps = max((int(np.isfinite(c["rec"][:, 0, 0]).sum()) for c in calls), default=0)
    rec = np.stack([c["rec"][:n_steps] for c in calls]) if calls else np.zeros((0, 0, N_LAYERS, len(METRICS)))
    meta = [c["meta"] for c in calls]
    pix = np.array([[c["pix"][k] for k in ("t_w", "p_w", "t_a", "p_a")] for c in calls], np.float32)
    np.savez_compressed(_ST["log_dir"] / f"attn_i{init}.npz", rec=rec, pix=pix, metrics=np.array(METRICS),
                        meta=json.dumps(meta), result=json.dumps({k: result.get(k) for k in (
                            "success_orig", "first_close", "first_close_object", "n_steps", "steps")}, default=str))
    st["calls"] = []


def attn_from_env(policy: Any, raw: str) -> dict[str, Any]:
    return attach_attn(policy, json.loads(Path(raw).read_text() if os.path.isfile(raw) else raw))
