"""KV-masking stage 0-c (open-loop): the training-loss dependence of each (layer band × region) cell of the cache,
and whether cheap online estimators rank the cells the same way (what the dependence-targeted mask M1 needs).

Frames: HuggingFaceVLA/libero demonstrations of the LIBERO-Goal / -Object tasks (local parquet copy; task table from
the Hub meta), official openpi pi05_libero with its own inputs (OpenpiPre) and quantile-normalised 10-step action
chunks as targets. Per frame and flow time τ (one shared noise per frame): the prefix cache is built once, then one
action-expert pass (denoise_step) at x_τ = τ·ε + (1 − τ)·a gives the flow-matching loss ‖v̂ − (ε − a)‖² (7 action dims).
  G_c        loss with cell c knocked out of the action expert's attention − loss without (the true dependence)
  E_gate     −∂loss/∂o_c, o_c = an additive logit offset on cell c's positions (first-order knockout; one backward)
  E_gradV    −Σ_c ∂loss/∂V · V over the cell's positions (attribution patching of zeroing its values)
  E_attn     attention mass of the action tokens on the cell × mean ‖v‖ there (the "attention amount" heuristic)
Cells: region ∈ cam1 (agentview) · cam2 (wrist) · instr · textrest (<bos>, "\\n") × band ∈ 0–7 · 8–11 · 12–15 · 16–17.
Output <OUT>/est/<suite>.csv (frame × τ × cell) and summary.json (mean G per cell and τ, Spearman of each estimator).

Usage: python mt0c_est.py --gpu 1 [--frames 64] [--taus 0.9,0.6,0.3,0.1] [--suites libero_goal,libero_object]
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "libero_ckpt"))
sys.path.insert(0, str(HERE))

OUT = Path("/outputs/VLA-shortcut-exps/analysis/kvmask/mt0/c_est")
# Goal / Object files of HuggingFaceVLA/libero (rev of T008), downloaded 2026-12-19: the migrated hf_libero copy
# holds only the LIBERO-10 files
DATA = Path("/data0/woosung/datasets/VLA-shortcut-exps/libero/hf_goal_obj/data/chunk-000")
EPISODES = Path("/data0/woosung/datasets/VLA-shortcut-exps/libero/meta_dl/meta/episodes/chunk-000/file-000.parquet")
BANDS = {"L0-7": range(0, 8), "L8-11": range(8, 12), "L12-15": range(12, 16), "L16-17": range(16, 18)}
REGIONS = ("cam1", "cam2", "instr", "textrest")
CELLS = [(r, b) for r in REGIONS for b in BANDS]
CHUNK = 10


def suite_instructions(suite: str) -> list[str]:
    return [t["original"] if "original" in t else t["instruction"]
            for t in json.loads((HERE.parent / "instructions" / f"{suite}.json").read_text())["tasks"]]


def load_frames(suite: str, n: int, seed: int) -> list[dict]:
    import pandas as pd
    import pyarrow.parquet as pq

    # the data files' task_index does not follow meta/tasks.parquet: take each episode's task from meta/episodes
    eps = pd.read_parquet(EPISODES)
    instr = {s.lower().strip() for s in suite_instructions(suite)}
    ep_task = {int(r.episode_index): r.tasks[0] for r in eps.itertuples() if r.tasks[0].lower().strip() in instr}
    assert len({t for t in ep_task.values()}) == 10, f"{suite}: matched {len(set(ep_task.values()))} of 10 tasks"
    rows = []
    for f in sorted(glob.glob(str(DATA / "*.parquet"))):
        try:
            pf = pq.ParquetFile(f)
        except Exception:  # noqa: BLE001 (truncated file)
            continue
        df = pf.read(columns=["episode_index", "frame_index", "action"]).to_pandas()
        df = df[df.episode_index.isin(ep_task)]
        if len(df):
            df["file"] = f
            rows.append(df)
    df = pd.concat(rows)
    ep_len = df.groupby("episode_index").frame_index.max()
    df = df[df.frame_index + CHUNK - 1 <= df.episode_index.map(ep_len)]
    rng = np.random.default_rng(seed)
    pick = df.iloc[rng.choice(len(df), size=n, replace=False)]
    out = []
    for r in pick.itertuples():
        t = pq.read_table(r.file, filters=[("episode_index", "=", r.episode_index)]).to_pandas()
        t = t.sort_values("frame_index").set_index("frame_index")
        fr = t.loc[r.frame_index]
        out.append(dict(task=ep_task[int(r.episode_index)], episode=int(r.episode_index), frame=int(r.frame_index),
                        image=fr["observation.images.image"]["bytes"], image2=fr["observation.images.image2"]["bytes"],
                        state=np.asarray(fr["observation.state"], dtype=np.float32),
                        actions=np.stack([np.asarray(t.loc[r.frame_index + k, "action"], dtype=np.float32)
                                          for k in range(CHUNK)])))
    return out


def decode(b: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--taus", default="0.9,0.6,0.3,0.1")
    ap.add_argument("--suites", default="libero_goal,libero_object")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check-orientation", action="store_true", help="write one dataset frame next to an env frame")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    import pandas as pd
    import torch
    from scipy.stats import spearmanr

    import common
    import openpi_libero
    from ko_hooks import region_masks

    from lerobot.policies.common.vla_utils import OPENPI_ATTENTION_MASK_VALUE, make_att_2d_masks

    common.ensure_libero_config()
    OUT.mkdir(parents=True, exist_ok=True)
    taus = [float(x) for x in a.taus.split(",")]
    summary = {}
    for suite in a.suites.split(","):
        policy, pre, _post, _env_pre, _env_post, tk, _meta = openpi_libero.load("openpi:pi05_libero", suite, 5, "cuda")
        model = policy.model
        expert = model.paligemma_with_expert.gemma_expert.model.layers
        st = openpi_libero.norm_stats()
        q01, q99 = st["q01"][:7], st["q99"][:7]
        frames = load_frames(suite, a.frames, a.seed)
        if a.check_orientation:
            import imageio.v2 as imageio

            imageio.imwrite(OUT / f"orient_{suite}.png", np.concatenate([decode(frames[0]["image"]),
                                                                         decode(frames[0]["image2"])], 1))
        # hooks: per-layer additive offsets on cell columns (gate / knockout) + attention mass capture
        S: dict = {}

        def pre_hook(L: int):
            def hook(_m, args, kwargs):
                if "cols" not in S:
                    return None
                m = kwargs["attention_mask"].clone()
                P = S["P"]
                add = torch.zeros_like(m[..., :P])
                for ci, (r, b) in enumerate(CELLS):
                    if L in BANDS[b]:
                        off = S["off"][L][ci]
                        add = add + off * S["cols"][r][:, None, None, :].to(m.dtype)
                m = torch.cat([(m[..., :P].float() + add).to(m.dtype), m[..., P:]], -1)
                kwargs["attention_mask"] = m
                if S.get("want_mass"):
                    hs = args[0] if args else kwargs["hidden_states"]
                    att = _m
                    q = att.q_proj(hs).view(*hs.shape[:-1], -1, att.head_dim).transpose(1, 2)
                    k = att.k_proj(hs).view(*hs.shape[:-1], -1, att.head_dim).transpose(1, 2)
                    from transformers.models.gemma.modeling_gemma import apply_rotary_pos_emb

                    cos, sin = kwargs["position_embeddings"]
                    q, k = apply_rotary_pos_emb(q, k, cos, sin)
                    kp = S["cache"].layers[L].keys
                    keys = torch.cat([kp, k], 2).float()
                    nrep = q.shape[1] // keys.shape[1]
                    keys = keys.repeat_interleave(nrep, 1)
                    logits = (q.float() @ keys.transpose(-1, -2)) * att.scaling + m.float()
                    w = logits.softmax(-1)[..., :P].mean((1, 2))  # (B, P): mean over heads and action queries
                    S["mass"][L] = w.detach()
                return args, kwargs

            return hook

        hs = [expert[L].self_attn.register_forward_pre_hook(pre_hook(L), with_kwargs=True) for L in range(len(expert))]
        rows = []
        g = torch.Generator(device="cuda").manual_seed(a.seed)
        for fi, f in enumerate(frames):
            im = torch.from_numpy(decode(f["image"])).permute(2, 0, 1)[None].float() / 255
            im2 = torch.from_numpy(decode(f["image2"])).permute(2, 0, 1)[None].float() / 255
            batch = pre({"observation.images.image": im, "observation.images.image2": im2,
                         "observation.state": torch.from_numpy(f["state"])[None], "task": [f["task"]]})
            images, img_masks = policy._preprocess_images(batch)
            from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

            tokens, masks = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
            with torch.no_grad():
                pe, ppad, patt = model.embed_prefix(images, img_masks, tokens, masks)
                m4 = model._prepare_attention_masks_4d(make_att_2d_masks(ppad, patt),
                                                       dtype=pe.dtype if model.use_typed_attention_masks else None)
                model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
                _, cache = model.paligemma_with_expert.forward(attention_mask=m4,
                                                               position_ids=torch.cumsum(ppad, 1) - 1,
                                                               past_key_values=None, inputs_embeds=[pe, None],
                                                               use_cache=True)
            reg = region_masks(tk, tokens, masks, ppad)
            S["cols"] = {r: reg[r] for r in REGIONS}
            S["P"] = ppad.shape[1]
            act = torch.from_numpy(2 * (f["actions"] - q01) / (q99 - q01 + 1e-6) - 1).float().cuda()[None]
            a32 = torch.zeros(1, CHUNK, model.config.max_action_dim, device="cuda")
            a32[..., :7] = act
            noise = torch.randn(a32.shape, generator=g, device="cuda")
            vnorm = {L: cache.layers[L].values.float().norm(dim=-1).mean(1)[0] for L in range(len(expert))}  # (P,)
            for tau in taus:
                x_t = tau * noise + (1 - tau) * a32
                tgt = (noise - a32)[..., :7]
                t = torch.full((1,), tau, device="cuda")

                def loss_of(off_vals, want_grad=False, want_mass=False):
                    S["off"] = off_vals
                    S["want_mass"] = want_mass
                    S["mass"] = {}
                    S["cache"] = cache
                    v = model.denoise_step(prefix_pad_masks=ppad, past_key_values=cache, x_t=x_t, timestep=t)
                    return ((v[..., :7].float() - tgt) ** 2).mean()

                zeros = {L: torch.zeros(len(CELLS), device="cuda") for L in range(len(expert))}
                # baseline + estimators (one backward through the action expert)
                offs = {L: torch.zeros(len(CELLS), device="cuda", requires_grad=True) for L in range(len(expert))}
                vals = []
                for L in range(len(expert)):
                    lay = cache.layers[L]
                    lay._v0 = lay.values
                    lay.values = lay.values.detach().clone().requires_grad_(True)
                    vals.append(lay.values)
                with torch.enable_grad():
                    l0 = loss_of(offs, want_mass=True)
                    gr = torch.autograd.grad(l0, [offs[L] for L in range(len(expert))] + vals)
                mass = dict(S["mass"])
                goff, gv = gr[: len(expert)], gr[len(expert):]
                for L in range(len(expert)):
                    cache.layers[L].values = cache.layers[L]._v0
                with torch.no_grad():
                    for ci, (r, b) in enumerate(CELLS):
                        col = S["cols"][r][0]
                        e_gate = -sum(float(goff[L][ci]) for L in BANDS[b])
                        e_gv = -sum(float((gv[L][0] * vals[L][0].detach()).sum(-1)[:, col].sum()) for L in BANDS[b])
                        e_att = sum(float(mass[L][0][col].sum() * vnorm[L][col].mean()) for L in BANDS[b]) \
                            if col.any() else 0.0
                        ko = {L: zeros[L].clone() for L in range(len(expert))}
                        for L in BANDS[b]:
                            ko[L][ci] = OPENPI_ATTENTION_MASK_VALUE
                        gko = float(loss_of(ko)) - float(l0)
                        rows.append(dict(suite=suite, frame=fi, task=f["task"], tau=tau, region=r, band=b,
                                         loss0=float(l0), G=gko, E_gate=e_gate, E_gradV=e_gv, E_attn=e_att))
            S.pop("cols", None)
            if fi % 8 == 0:
                print(f"{suite} frame {fi + 1}/{len(frames)}", flush=True)
        for h in hs:
            h.remove()
        df = pd.DataFrame(rows)
        df.to_csv(OUT / f"{suite}.csv", index=False)
        res = {}
        for tau, d in list(df.groupby("tau")) + [("all", df)]:
            mean = d.groupby(["region", "band"])[["G", "E_gate", "E_gradV", "E_attn"]].mean()
            res[str(tau)] = {"G_mean": {f"{r}|{b}": round(v, 5) for (r, b), v in mean.G.items()},
                             **{f"spearman_{e}": round(float(spearmanr(mean.G, mean[e]).statistic), 3)
                                for e in ("E_gate", "E_gradV", "E_attn")}}
            # per-frame ranking agreement (median over frames)
            for e in ("E_gate", "E_gradV", "E_attn"):
                rho = [spearmanr(x.G, x[e]).statistic for _, x in d.groupby(["frame", "tau"]) if x.G.std() > 0]
                res[str(tau)][f"frame_median_spearman_{e}"] = round(float(np.nanmedian(rho)), 3)
        summary[suite] = res
        print(json.dumps(res["all"], indent=1), flush=True)
        del policy, model
        torch.cuda.empty_cache()
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
