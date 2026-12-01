"""Stage 0: VPD wiring on the real pi05lib is exact (CPU by default; `--device cuda` for the one GPU check).

    OPENBLAS_CORETYPE=SkylakeX HF_HUB_OFFLINE=1 .venv312/bin/python scripts/shortcut/vpd/stage0_exactness.py \
        --out /outputs/VLA-shortcut-exps/vpd/stage0/cpu

On `--n` held-out LIBERO frames (policy preprocessor, per-sample fixed noise and t):
  1. reference velocity v_ref = action_out_proj output of PI05Pytorch.forward (the training forward), and the
     reference action chunk a_ref = predict_action_chunk (KV-cache inference path, 10 Euler steps);
  2. install PiComponentLinear on config B (28 matrices) with random V, U (before any training);
  3. checks, each `torch.equal` (bit-exact):
       forward_target       PI05Pytorch.forward again (wrappers in target mode)
       staged_target        prepare(start=3) + target_pass (the cached-prefix path the trainer uses)
       staged_ones_delta    all masks 1 + Δ mask 1, component mode, with grad + per-layer checkpoint
       kv_target            predict_action_chunk, wrappers in target mode
       kv_ones_delta        predict_action_chunk, component mode, all masks 1 + Δ mask 1 (stream-shaped masks)
  4. D (velocity MSE / σ²) of the "unmasked" model (masks 1, Δ excluded) before and after the faithfulness
     warmup, for config A (`--warmup-config`, 400 AdamW steps at lr 1e-3, as the reference).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import nano_param_decomp_run as ref  # noqa: E402
import pi05_vpd as pv  # noqa: E402
import train as tr  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--config", default="B")
    ap.add_argument("--warmup-config", default="A")
    ap.add_argument("--warmup-steps", type=int, default=400)
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res: dict = {"args": vars(args)}
    T: dict[str, float] = {}
    dev = torch.device(args.device)

    t0 = time.time()
    policy, pre = tr.load_policy(args.device)
    T["load"] = time.time() - t0
    model = policy.model
    adim = policy.config.output_features["action"].shape[0]
    stack = pv.JointStack.from_pi05(model, adim)
    res["dtype"] = str(model.paligemma_with_expert.paligemma.model.language_model.layers[0].self_attn.q_proj.weight.dtype)

    ds = tr.build_dataset(policy.config.chunk_size)
    _, eval_idx = tr.split_indices(ds, 0.1, args.seed)
    pick = sorted(random.Random(args.seed).sample(eval_idx, args.n))
    batch = next(tr.loader(ds, pick, args.n, 0, 0, shuffle=False))
    obs = pre(batch)
    cfg = policy.config
    noise, tt = pv.per_sample_noise_time(
        batch["episode_index"].tolist(), batch["frame_index"].tolist(), (cfg.chunk_size, cfg.max_action_dim), args.seed,
        cfg.time_sampling_beta_alpha, cfg.time_sampling_beta_beta, cfg.time_sampling_scale, cfg.time_sampling_offset,
    )
    noise, tt = noise.to(dev), tt.to(dev)
    res["frames"] = list(zip(batch["episode_index"].tolist(), batch["frame_index"].tolist(), strict=True))
    res["t"] = tt.tolist()

    def training_forward_velocity() -> torch.Tensor:
        got = {}
        h = model.action_out_proj.register_forward_hook(lambda m, i, o: got.__setitem__("v", o.detach()))
        try:
            images, img_masks = policy._preprocess_images(obs)
            from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

            with torch.no_grad():
                model.forward(images, img_masks, obs[OBS_LANGUAGE_TOKENS], obs[OBS_LANGUAGE_ATTENTION_MASK], policy.prepare_action(obs), noise, tt)
        finally:
            h.remove()
        return got["v"][..., :adim].float()

    def kv_chunk() -> torch.Tensor:
        with torch.no_grad():
            return policy.predict_action_chunk(obs, noise=noise).float()

    t0 = time.time()
    v_ref = training_forward_velocity()
    T["forward_ref"] = time.time() - t0
    t0 = time.time()
    a_ref = kv_chunk()
    T["kv_ref"] = time.time() - t0

    layers = pv.parse_layers(pv.CONFIGS.get(args.config, args.config))
    start = min(layers["vlm"] + layers["ae"])
    checks: dict[str, dict] = {}

    def record(name: str, got: torch.Tensor, want: torch.Tensor) -> None:
        checks[name] = {"bit_exact": bool(torch.equal(got, want)), "max_abs": float((got - want).abs().max())}
        print(f"[stage0] {name}: {checks[name]}", flush=True)

    # diagnostics (not exactness of the wrapper): is the original model itself repeatable here, and does an
    # install → uninstall round trip leave it unchanged?
    diag: dict[str, dict] = {}
    for i in range(2):
        v = training_forward_velocity()
        diag[f"ref_repeat_{i}"] = {"bit_exact": bool(torch.equal(v, v_ref)), "max_abs": float((v - v_ref).abs().max())}
    tmp = pv.install(model, pv.module_specs(layers), lambda sp, di, do: pv.default_c(sp.kind, di, do))
    pv.uninstall(model, tmp)
    del tmp
    v = training_forward_velocity()
    diag["after_uninstall"] = {"bit_exact": bool(torch.equal(v, v_ref)), "max_abs": float((v - v_ref).abs().max())}
    res["diagnostics"] = diag
    print(f"[stage0] diagnostics: {diag}", flush=True)
    for p in model.parameters():
        p.requires_grad_(True)  # undo the round trip's freeze so install below sees the same state as before

    wrappers = pv.install(model, pv.module_specs(layers), lambda sp, di, do: pv.default_c(sp.kind, di, do))
    res["C"] = {n: w.C for n, w in wrappers.items()}

    record("forward_target", training_forward_velocity(), v_ref)
    t0 = time.time()
    cache = pv.prepare(policy, stack, obs, noise, tt, start)
    v_staged, acts = pv.target_pass(stack, cache, wrappers)
    T["staged_target"] = time.time() - t0
    record("staged_target", v_staged, v_ref)
    cache.v_target = v_staged
    shapes = {n: (*cache.valid[w.spec.stream].shape, w.C) for n, w in wrappers.items()}
    ones = {n: torch.ones(s, device=dev, requires_grad=True) for n, s in shapes.items()}
    dones = {n: torch.ones(s[:-1], device=dev) for n, s in shapes.items()}
    t0 = time.time()
    v1 = pv.run_layers(stack, cache, wrappers, ones, dones, None, use_checkpoint=True)
    record("staged_ones_delta", v1.detach(), v_ref)
    v1.sum().backward()  # backward through the checkpointed masked forward runs
    T["staged_ones_fwd_bwd"] = time.time() - t0
    res["mask_grad_finite"] = all(torch.isfinite(m.grad).all().item() for m in ones.values())
    record("kv_target", kv_chunk(), a_ref)
    with pv.component_mode(wrappers, {n: m.detach() for n, m in ones.items()}, dones):
        record("kv_ones_delta", kv_chunk(), a_ref)
    res["valid_positions"] = {s: cache.valid[s].sum(1).tolist() for s in pv.STREAMS}
    res["seq_len"] = {s: cache.valid[s].shape[1] for s in pv.STREAMS}

    # D of the unmasked model (Δ excluded) before / after the faithfulness warmup, on --warmup-config.
    inv_var = 1.0 / v_ref.reshape(-1, adim).var(0, unbiased=False)  # σ² from these frames only (stage-0 sanity)
    res["inv_var_note"] = "stage 0 uses σ² of these n frames; training uses the calibration set (train.py)"
    wl = pv.parse_layers(pv.CONFIGS.get(args.warmup_config, args.warmup_config))
    wnames = {sp.name for sp in pv.module_specs(wl)}
    sub = {n: w for n, w in wrappers.items() if n in wnames}
    cache_w = pv.prepare(policy, stack, obs, noise, tt, min(wl["vlm"] + wl["ae"]))
    cache_w.v_target = v_ref

    def d_unmasked() -> float:
        m = {n: torch.ones(*cache_w.valid[w.spec.stream].shape, w.C, device=dev) for n, w in sub.items()}
        z = {n: torch.zeros(cache_w.valid[w.spec.stream].shape, device=dev) for n, w in sub.items()}
        with torch.no_grad():
            return pv.velocity_divergence(pv.run_layers(stack, cache_w, sub, m, z, None, False), v_ref, inv_var).item()

    warm = {"before": {"D_unmasked": d_unmasked(), "faith": ref.faithfulness_loss(sub).item(), "delta": tr.delta_report(sub)}}
    t0 = time.time()
    hist = tr.faithfulness_warmup(sub, args.warmup_steps, 1e-3)
    T["warmup"] = time.time() - t0
    warm["after"] = {"D_unmasked": d_unmasked(), "faith": ref.faithfulness_loss(sub).item(), "delta": tr.delta_report(sub)}
    warm["hist"] = hist
    warm["paper_final_delta_l2"] = 2.4e-6
    res["warmup"] = warm
    print(f"[stage0] warmup {args.warmup_config}: faith {warm['before']['faith']:.3e} → {warm['after']['faith']:.3e}, "
          f"D_unmasked {warm['before']['D_unmasked']:.3e} → {warm['after']['D_unmasked']:.3e}", flush=True)
    res["checks"] = checks
    res["all_bit_exact"] = all(c["bit_exact"] for c in checks.values())
    res["time_s"] = T
    res["device"] = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    (out / "stage0.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(f"[stage0] all bit-exact: {res['all_bit_exact']}; wrote {out / 'stage0.json'}", flush=True)


if __name__ == "__main__":
    main()
