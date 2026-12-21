"""KV-masking pilot (stage 1): continue training openpi's pi05_libero on its own data (HuggingFaceVLA/libero, all 4
suites) while the action expert's attention to chosen prefix KV columns is masked, per sample and per layer.

Conditions (--cond): with probability --p per sample (otherwise unmasked)
  none     no masking (control: same extra steps)
  m0       wrist image (cam2) × layers 8–15 (the stage-0 bottleneck)
  mrand    (agentview or wrist, uniform) × a random contiguous 8-layer window (start 0–10): same amount as m0
  m0agent  agentview (cam1) × layers 8–15
Scope (--scope): expert = action expert + action/time projections trained, VLM frozen (its stream runs without
autograd); full = everything (gradient checkpointing; with --ema-cpu --ema-every 10 --opt-chunk 300 at
batch 16 × accum 4 it peaks at ~71 GB allocated, ~12 s/step on one H100-class GPU).

The mask: one training forward (prefix + suffix jointly, as lerobot PI05 / openpi), additive −inf
(OPENPI_ATTENTION_MASK_VALUE) on rows of the action tokens × the chosen prefix columns, in the chosen layers only,
through paligemma_with_expert.forward's attention_fn. The VLM's own attention is untouched. Inference uses no mask.

Recipe (openpi pi05_libero, config.py main): AdamW (b1 0.9, b2 0.95, eps 1e-8, wd 1e-10), clip 1.0, lr 5e-5
constant after warmup (--warmup), EMA 0.999 (saved as the eval weights), flow time Beta(1.5, 1) · 0.999 + 0.001,
noise N(0, 1), action chunk 10, quantile-normalised actions, prompt "<bos>{instruction}\\n" (no state), images
resize_with_pad 224; augmentation: agentview random crop 95 % + resize + rotate ±5°, both cameras color jitter
(brightness 0.3, contrast 0.4, saturation 0.5). Differences: the loss is over the 7 real action dims (lerobot;
openpi averages the 32 padded dims), frames without a full 10-step chunk ahead are not sampled (openpi pads), batch
is smaller (--bs × --accum), bf16 weights with fp32 master copies of the trained parameters.

Output <out>/: train.json, log.jsonl (step, loss, loss_masked, loss_unmasked, lr, s/step), trainable.safetensors
(EMA of the trained parameters, bf16) → evaluate with --checkpoint openpi:kvmask=<out>.

Usage: python train_kvmask.py --cond m0 --scope expert --steps 5000 --bs 32 --accum 2 --gpu 1 --out DIR
       [--check]  (mask implementation checks, no training)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "libero_ckpt"), str(HERE.parent / "vlabench"), str(HERE)]

STORE = Path("/data3/woosung/datasets/VLA-shortcut-exps/libero/kvmask_store")
CHUNK = 10
N_LAYERS = 18
COND_DOC = {"none": "no mask", "m0": "cam2 × L8–15", "mrand": "cam1|cam2 × random 8-layer window",
            "m0agent": "cam1 × L8–15"}


# ------------------------------------------------------------------ data


class FrameData:
    """Map-style dataset over frames with a full 10-step action chunk ahead in the same episode."""

    def __init__(self, q01: np.ndarray, q99: np.ndarray) -> None:
        z = np.load(STORE / "index.npz")
        self.z = {k: z[k] for k in z.files}
        ep, fr = self.z["episode"], self.z["frame"]
        ok = fr + CHUNK - 1 < self.z["ep_len"][ep]
        self.idx = np.nonzero(ok)[0]
        self.q01, self.q99 = q01.astype(np.float32), q99.astype(np.float32)
        self.blob = None
        self.tk = None

    def __len__(self) -> int:
        return len(self.idx)

    def _img(self, off: int, n: int) -> np.ndarray:
        import io

        from PIL import Image
        from vlabench_policy import resize_224

        if self.blob is None:
            self.blob = np.memmap(STORE / "images.bin", dtype=np.uint8, mode="r")
        return resize_224(np.asarray(Image.open(io.BytesIO(self.blob[off: off + n].tobytes())).convert("RGB")))

    def __getitem__(self, i: int) -> dict:
        import torch
        from vlabench_policy import prompt_ids

        if self.tk is None:
            from common import load_tokenizer

            self.tk = load_tokenizer()
        j = int(self.idx[i])
        z = self.z
        a = z["action"][j: j + CHUNK]
        a = 2 * (a - self.q01) / (self.q99 - self.q01 + 1e-6) - 1
        ids, mask = prompt_ids(self.tk, str(z["tasks"][z["task"][j]]))
        return {"image": torch.from_numpy(self._img(z["off_img"][j], z["len_img"][j])).permute(2, 0, 1),
                "image2": torch.from_numpy(self._img(z["off_wr"][j], z["len_wr"][j])).permute(2, 0, 1),
                "tokens": ids, "masks": mask, "actions": torch.from_numpy(a.astype(np.float32))}


def augment(x, wrist: bool, gen):
    """openpi preprocess_observation(train=True) on a [0, 1] B×3×224×224 batch (augmax semantics, approximately)."""
    import torch
    import torch.nn.functional as F

    B, _, H, W = x.shape
    dev = x.device
    if not wrist:  # random crop 95 % → resize back, then rotate ±5°, as one affine sampling each
        s = 0.95
        tx = (torch.rand(B, device=dev, generator=gen) * 2 - 1) * (1 - s)
        ty = (torch.rand(B, device=dev, generator=gen) * 2 - 1) * (1 - s)
        ang = (torch.rand(B, device=dev, generator=gen) * 2 - 1) * math.radians(5)
        c, sn = torch.cos(ang), torch.sin(ang)
        theta = torch.stack([torch.stack([s * c, -s * sn, tx], -1), torch.stack([s * sn, s * c, ty], -1)], 1)
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    # color jitter: brightness, contrast, saturation factors U[1 − r, 1 + r]
    def u(r):
        return (1 + (torch.rand(B, 1, 1, 1, device=dev, generator=gen) * 2 - 1) * r)

    x = (x * u(0.3)).clamp(0, 1)
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2])[:, None]
    x = ((x - gray.mean((2, 3), keepdim=True)) * u(0.4) + gray.mean((2, 3), keepdim=True)).clamp(0, 1)
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2])[:, None]
    x = ((x - gray) * u(0.5) + gray).clamp(0, 1)
    return x


# ------------------------------------------------------------------ masks


def sample_mask_plan(cond: str, p: float, B: int, rng: random.Random) -> list[tuple[str, list[int]] | None]:
    """Per sample: None (unmasked) or (region, layers)."""
    plan: list[tuple[str, list[int]] | None] = []
    for _ in range(B):
        if cond == "none" or rng.random() >= p:
            plan.append(None)
        elif cond == "m0":
            plan.append(("cam2", list(range(8, 16))))
        elif cond == "m0agent":
            plan.append(("cam1", list(range(8, 16))))
        elif cond == "mrand":
            s = rng.randint(0, 10)
            plan.append((rng.choice(["cam1", "cam2"]), list(range(s, s + 8))))
        else:
            raise ValueError(cond)
    return plan


def layer_adds(plan, region_cols: dict, P: int, K: int, device, dtype):
    """{layer: (B, 1, 1, K) additive mask on prefix columns} for layers with at least one masked sample."""
    import torch

    from lerobot.utils.constants import OPENPI_ATTENTION_MASK_VALUE

    adds: dict[int, object] = {}
    for b, pl in enumerate(plan):
        if pl is None:
            continue
        region, layers = pl
        for L in layers:
            if L not in adds:
                adds[L] = torch.zeros(len(plan), 1, 1, K, device=device, dtype=dtype)
            col = region_cols[region][b]  # (P,) bool
            adds[L][b, 0, 0, :P][col] = OPENPI_ATTENTION_MASK_VALUE
    return adds


class MaskedAttention:
    """attention_fn for paligemma_with_expert.forward: applies `adds[L]` to the action-token rows (≥ P) of the joint
    mask in layer L, then lerobot's default joint attention."""

    def __init__(self, model) -> None:
        self.layer_of = {id(l.self_attn): i
                         for i, l in enumerate(model.paligemma_with_expert.paligemma.model.language_model.layers)}
        self.adds: dict = {}
        self.P = 0
        self.calls: list[int] = []

    def __call__(self, self_attn, query, key, value, mask, scaling, part):
        from lerobot.policies.pi05.modeling_pi05 import _joint_attention

        assert part == "all", part
        L = self.layer_of[id(self_attn)]
        self.calls.append(L)
        add = self.adds.get(L)
        if add is not None:
            rows = torch_rows(mask, self.P)
            mask = mask + add.to(mask.dtype) * rows
        return _joint_attention(self_attn, query, key, value, mask, scaling, False)


def torch_rows(mask, P: int):
    import torch

    r = torch.zeros(1, 1, mask.shape[2], 1, device=mask.device, dtype=mask.dtype)
    r[:, :, P:] = 1
    return r


# ------------------------------------------------------------------ forward


def forward_loss(model, images, img_masks, tokens, masks, actions, noise, time_, att: MaskedAttention, plan, tk,
                 expert_only: bool):
    """lerobot PI05FlowMatching.forward with the per-layer action-row mask; per-sample loss (B,) over 7 dims."""
    import torch
    import torch.nn.functional as F
    from ko_hooks import region_masks

    from lerobot.policies.common.flow_matching import FlowConvention, make_flow_matching_inputs
    from lerobot.policies.common.vla_utils import make_att_2d_masks

    x_t, u_t, model_time = make_flow_matching_inputs(actions, noise, time_, convention=FlowConvention.NOISE_AT_ONE)
    ctx = torch.no_grad() if expert_only else torch.enable_grad()
    with ctx:
        prefix_embs, prefix_pad, prefix_att = model.embed_prefix(images, img_masks, tokens, masks)
    suffix_embs, suffix_pad, suffix_att, adarms = model.embed_suffix(x_t, model_time)
    prefix_embs, suffix_embs = prefix_embs.to(torch.bfloat16), suffix_embs.to(torch.bfloat16)
    pad = torch.cat([prefix_pad, suffix_pad], 1)
    am = torch.cat([prefix_att, suffix_att], 1)
    m4 = model._prepare_attention_masks_4d(make_att_2d_masks(pad, am))
    pos = torch.cumsum(pad, 1) - 1
    P = prefix_pad.shape[1]
    reg = region_masks(tk, tokens, masks, prefix_pad)
    att.P = P
    att.adds = layer_adds(plan, reg, P, m4.shape[-1], m4.device, m4.dtype)
    att.calls = []
    (_, suffix_out), _ = model.paligemma_with_expert.forward(
        attention_mask=m4, position_ids=pos, past_key_values=None, inputs_embeds=[prefix_embs, suffix_embs],
        use_cache=False, adarms_cond=[None, adarms], suppress_prefix_grads=expert_only, attention_fn=att)
    v_t = model.action_out_proj(suffix_out[:, -CHUNK:].float())
    return F.mse_loss(u_t, v_t, reduction="none")[..., :7].mean((1, 2))


# ------------------------------------------------------------------ main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cond", choices=list(COND_DOC), required=True)
    ap.add_argument("--scope", choices=["expert", "full"], default="expert")
    ap.add_argument("--p", type=float, default=0.3)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--ema-cpu", action="store_true", help="keep the fp32 EMA in host memory (full scope)")
    ap.add_argument("--ema-every", type=int, default=1, help="update the EMA every N steps with decay ema**N")
    ap.add_argument("--opt-chunk", type=float, default=0,
                    help="optimizer step over chunks of this many M params, each chunk's fp32 grads made and freed "
                         "in turn (0 = all at once); full scope")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    import torch
    from safetensors.torch import save_file

    import openpi_libero

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    policy, _pre, _post, _ep, _epost, tk, _meta = openpi_libero.load("openpi:pi05_libero", "libero_goal", 5, "cuda")
    model = policy.model
    st = openpi_libero.norm_stats()
    data = FrameData(st["q01"][:7], st["q99"][:7])
    att = MaskedAttention(model)
    if a.check:
        check(a, policy, model, data, att, tk)
        return

    # trainable parameters
    for p in policy.parameters():
        p.requires_grad_(False)
    if a.scope == "expert":
        mods = [model.paligemma_with_expert.gemma_expert, model.action_in_proj, model.action_out_proj,
                model.time_mlp_in, model.time_mlp_out]
    else:
        mods = [model]
        model.gradient_checkpointing_enable()
    names = {id(p): n for n, p in policy.named_parameters()}
    params = []
    seen = set()
    for m in mods:
        for p in m.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                p.requires_grad_(True)
                params.append(p)
    pnames = [names[id(p)] for p in params]
    master = [p.detach().float().clone().requires_grad_(True) for p in params]
    ema = [m.detach().to("cpu").pin_memory() if a.ema_cpu else m.detach().clone() for m in master]
    chunks, cur, size = [], [], 0
    for i, m in enumerate(master):
        cur.append(i)
        size += m.numel()
        if a.opt_chunk and size >= a.opt_chunk * 1e6:
            chunks.append(cur)
            cur, size = [], 0
    if cur:
        chunks.append(cur)
    opt = torch.optim.AdamW(master, lr=a.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)
    n_train = sum(p.numel() for p in params)
    info = dict(vars(a), cond_doc=COND_DOC[a.cond], n_trainable=n_train, n_frames=len(data),
                started=time.strftime("%Y-%m-%d %H:%M:%S"), recipe="openpi pi05_libero (see train_kvmask.py docstring)")
    (out / "train.json").write_text(json.dumps(info, indent=1))
    print(f"{a.cond}/{a.scope}: {n_train / 1e6:.1f} M trainable, {len(data)} frames", flush=True)

    loader = torch.utils.data.DataLoader(
        data, batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=True,
        generator=torch.Generator().manual_seed(a.seed), prefetch_factor=4)
    it = iter(loader)
    rng = random.Random(a.seed)
    gen = torch.Generator(device="cuda").manual_seed(a.seed)
    policy.train()
    log = open(out / "log.jsonl", "a")
    t0 = time.time()
    for step in range(1, a.steps + 1):
        lr = a.lr * min(1.0, step / max(a.warmup, 1))
        for g in opt.param_groups:
            g["lr"] = lr
        tot = {"loss": 0.0, "lm": [], "lu": []}
        for _ in range(a.accum):
            try:
                b = next(it)
            except StopIteration:
                it = iter(loader)
                b = next(it)
            imgs = []
            for k, wrist in (("image", False), ("image2", True)):
                x = b[k].cuda(non_blocking=True).float() / 255
                imgs.append(augment(x, wrist, gen) * 2 - 1)
            B = imgs[0].shape[0]
            images = [imgs[0], imgs[1], torch.full_like(imgs[0], -1)]
            img_masks = [torch.ones(B, dtype=torch.bool, device="cuda")] * 2 + \
                        [torch.zeros(B, dtype=torch.bool, device="cuda")]
            tokens, masks = b["tokens"].cuda(), b["masks"].cuda()
            act = torch.zeros(B, CHUNK, model.config.max_action_dim, device="cuda")
            act[..., :7] = b["actions"].cuda()
            noise = model.sample_noise(act.shape, act.device)
            tm = model.sample_time(B, act.device)
            plan = sample_mask_plan(a.cond, a.p, B, rng)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ls = forward_loss(model, images, img_masks, tokens, masks, act, noise, tm, att, plan, tk,
                                  a.scope == "expert")
            (ls.mean() / a.accum).backward()
            tot["loss"] += float(ls.mean()) / a.accum
            msk = torch.tensor([pl is not None for pl in plan], device=ls.device)
            tot["lm"] += ls[msk].tolist()
            tot["lu"] += ls[~msk].tolist()
        # global grad-norm clip (1.0) from the bf16 grads, then the step chunk by chunk (fp32 grads made and freed)
        with torch.no_grad():
            gn = torch.sqrt(sum(p.grad.float().pow(2).sum() for p in params if p.grad is not None))
            coef = float(torch.clamp(1.0 / (gn + 1e-6), max=1.0))
            for ch in chunks:
                for i in ch:
                    g = params[i].grad
                    master[i].grad = g.float().mul_(coef) if g is not None else torch.zeros_like(master[i])
                    params[i].grad = None
                opt.step()
                for i in ch:
                    master[i].grad = None
                    params[i].copy_(master[i])
            if step % a.ema_every == 0:
                d = a.ema ** a.ema_every
                for m, e in zip(master, ema, strict=True):
                    e.mul_(d).add_(m.to(e.device), alpha=1 - d)
        rec = {"step": step, "loss": round(tot["loss"], 5), "grad_norm": round(float(gn), 4), "lr": lr,
               "loss_masked": round(float(np.mean(tot["lm"])), 5) if tot["lm"] else None,
               "loss_unmasked": round(float(np.mean(tot["lu"])), 5) if tot["lu"] else None,
               "s_per_step": round((time.time() - t0) / step, 3),
               "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
        log.write(json.dumps(rec) + "\n")
        if step % 20 == 0 or step == 1:
            log.flush()
            print(json.dumps(rec), flush=True)
        if step % a.save_every == 0 or step == a.steps:
            sd = {n: e.to(torch.bfloat16).contiguous() for n, e in zip(pnames, ema, strict=True)}
            save_file(sd, str(out / "trainable.safetensors.tmp"))
            (out / "trainable.safetensors.tmp").replace(out / "trainable.safetensors")
            info.update(saved_step=step, saved=time.strftime("%Y-%m-%d %H:%M:%S"))
            (out / "train.json").write_text(json.dumps(info, indent=1))
            print(f"[save] step {step}", flush=True)
    (out / "DONE").touch()


def check(a, policy, model, data, att, tk) -> None:
    """(1) no mask: forward_loss == lerobot PI05FlowMatching.forward on the same inputs (7 dims);
    (2) mask m0 on all samples: per-sample loss == the inference-path knockout (embed_prefix → cache → denoise_step
    with ko_hooks' column mask on cam2 × L8–15), as in mt0c_est; (3) the mask changes only masked samples."""
    import torch

    from ko_hooks import region_masks
    from lerobot.policies.common.flow_matching import FlowConvention, make_flow_matching_inputs
    from lerobot.policies.common.vla_utils import OPENPI_ATTENTION_MASK_VALUE, make_att_2d_masks

    policy.eval()
    b = torch.utils.data.default_collate([data[i] for i in range(0, 4000, 1000)])
    B = 4
    images = [b["image"].cuda().float() / 255 * 2 - 1, b["image2"].cuda().float() / 255 * 2 - 1]
    images.append(torch.full_like(images[0], -1))
    img_masks = [torch.ones(B, dtype=torch.bool, device="cuda")] * 2 + [torch.zeros(B, dtype=torch.bool, device="cuda")]
    tokens, masks = b["tokens"].cuda(), b["masks"].cuda()
    act = torch.zeros(B, CHUNK, model.config.max_action_dim, device="cuda")
    act[..., :7] = b["actions"].cuda()
    g = torch.Generator(device="cuda").manual_seed(0)
    noise = torch.randn(act.shape, device="cuda", generator=g)
    tm = torch.tensor([0.9, 0.6, 0.3, 0.1], device="cuda")
    with torch.no_grad():
        l_none = forward_loss(model, images, img_masks, tokens, masks, act, noise, tm, att, [None] * B, tk, True)
        assert sorted(set(att.calls)) == list(range(N_LAYERS)), att.calls
        ref = model.forward(images, img_masks, tokens, masks, act, noise, tm)[..., :7].mean((1, 2))
        plan = [("cam2", list(range(8, 16)))] * 2 + [None] * 2
        l_m0 = forward_loss(model, images, img_masks, tokens, masks, act, noise, tm, att, plan, tk, True)
        # inference path knockout, per sample
        expert = model.paligemma_with_expert.gemma_expert.model.layers
        x_t, u_t, _ = make_flow_matching_inputs(act, noise, tm, convention=FlowConvention.NOISE_AT_ONE)
        pe, ppad, patt = model.embed_prefix(images, img_masks, tokens, masks)
        m4 = model._prepare_attention_masks_4d(make_att_2d_masks(ppad, patt),
                                               dtype=pe.dtype if model.use_typed_attention_masks else None)
        model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
        _, cache = model.paligemma_with_expert.forward(attention_mask=m4, position_ids=torch.cumsum(ppad, 1) - 1,
                                                       past_key_values=None, inputs_embeds=[pe, None], use_cache=True)
        reg = region_masks(tk, tokens, masks, ppad)
        P = ppad.shape[1]
        state = {"on": True}

        def hook(L):
            def h(_m, args, kwargs):
                if L in range(8, 16) and state["on"]:
                    m = kwargs["attention_mask"].clone()
                    col = reg["cam2"][:2]
                    sub = m[:2, :, :, :P]
                    sub[col[:, None, None, :].expand_as(sub)] = OPENPI_ATTENTION_MASK_VALUE
                    m[:2, :, :, :P] = sub
                    kwargs["attention_mask"] = m
                return args, kwargs
            return h

        hs = [expert[L].self_attn.register_forward_pre_hook(hook(L), with_kwargs=True) for L in range(N_LAYERS)]
        v = model.denoise_step(prefix_pad_masks=ppad, past_key_values=cache, x_t=x_t, timestep=tm)
        for h in hs:
            h.remove()
        l_inf = ((v[..., :7].float() - u_t[..., :7]) ** 2).mean((1, 2))
    res = {"loss_none": l_none.tolist(), "loss_lerobot_forward": ref.tolist(), "loss_m0_first2": l_m0.tolist(),
           "loss_knockout_inference_path_first2": l_inf.tolist()}
    print(json.dumps(res, indent=1))
    d1 = (l_none - ref).abs().max().item()
    d2 = (l_m0[:2] - l_inf[:2]).abs().max().item()
    d3 = (l_m0[2:] - l_none[2:]).abs().max().item()
    print(f"|none − lerobot forward| {d1:.2e}; |m0 − inference knockout| {d2:.2e} (rel "
          f"{d2 / l_inf[:2].abs().max().item():.2e}); unmasked samples changed by {d3:.2e}; "
          f"masked samples moved {(l_m0[:2] - l_none[:2]).tolist()}")


if __name__ == "__main__":
    main()
