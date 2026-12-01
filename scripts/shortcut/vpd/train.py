"""VPD on π0.5 attention: faithfulness warmup + main loop (the `decompose` of the reference, ported), with a
per-phase time / memory profile for the smoke. PREREG.md in this folder has the design and the numbers.

    # stage-1 smoke (GPU 1, under the queue lock; see run_gpu.sh)
    .venv312/bin/python scripts/shortcut/vpd/train.py --config A --batch 8 --steps 300 --out <dir>
    .venv312/bin/python scripts/shortcut/vpd/train.py --config B --batch 2 --steps 150 --out <dir>

Outputs in --out: config.json, log.jsonl (one row per logged step), evals.jsonl, summary.json
(step time, peak memory, per-phase memory, static byte counts, eval metrics).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

HERE = Path(__file__).resolve().parent
SHORTCUT = HERE.parent
for p in (str(HERE), str(SHORTCUT), str(SHORTCUT / "train")):
    if p not in sys.path:
        sys.path.insert(0, p)

import nano_param_decomp_run as ref  # noqa: E402
import pi05_vpd as pv  # noqa: E402

CKPT = "lerobot/pi05_libero_finetuned"
DATA_ROOT = Path(os.environ.get("SC_LIBERO_DATA_ROOT", "/data0/woosung/datasets/VLA-shortcut-exps/libero/hf_libero"))
DATASET_REPO = "HuggingFaceVLA/libero"
DATASET_REV = "86958911c0f959db2bbbdb107eb3e17c5f9c798e"


# ---------------------------------------------------------------------------- profiling
class Phases:
    """Wall time and peak allocated memory per named phase (CUDA-synchronised)."""

    def __init__(self, device: torch.device, enabled: bool = True) -> None:
        self.cuda = device.type == "cuda"
        self.enabled = enabled
        self.t: dict[str, float] = {}
        self.peak: dict[str, int] = {}
        self.base: dict[str, int] = {}

    @contextmanager
    def __call__(self, name: str):
        if not self.enabled:
            yield
            return
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            self.base[name] = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if self.cuda:
                torch.cuda.synchronize()
                self.peak[name] = torch.cuda.max_memory_allocated()
            self.t[name] = self.t.get(name, 0.0) + time.perf_counter() - t0


@contextmanager
def _null(_name: str):
    yield


# ---------------------------------------------------------------------------- method
def faithfulness_warmup(wrappers: dict[str, pv.PiComponentLinear], steps: int, lr: float, log_every: int = 50) -> list[tuple[int, float]]:
    """Reference warmup: AdamW (wd 0) on V, U only against the Δ-L2 (faithfulness) loss."""
    params = [p for w in wrappers.values() for p in (w.V, w.U)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    hist = []
    for i in range(steps):
        opt.zero_grad()
        loss = ref.faithfulness_loss(wrappers)
        loss.backward()
        opt.step()
        if i % log_every == 0 or i == steps - 1:
            hist.append((i, loss.item()))
    with torch.no_grad():
        hist.append((steps, ref.faithfulness_loss(wrappers).item()))
    return hist


def delta_report(wrappers: dict[str, pv.PiComponentLinear]) -> dict[str, dict[str, float]]:
    out = {}
    with torch.no_grad():
        for n, w in wrappers.items():
            d = w.weight_delta()
            Wt = w.W_target.float()
            out[n] = {"delta_mse": d.pow(2).mean().item(), "rel": (d.pow(2).sum() / Wt.pow(2).sum()).item()}
    return out


def ci_inputs(stack: pv.JointStack, cache: pv.StepCache, wrappers: dict[str, pv.PiComponentLinear]) -> tuple[Tensor, dict[str, Tensor]]:
    return pv.target_pass(stack, cache, wrappers)


def train_step(
    step: int,
    cfg: ref.Config,
    stack: pv.JointStack,
    wrappers: dict[str, pv.PiComponentLinear],
    ci_fn: pv.PiCITransformer,
    ppgd: pv.PiPersistentPGD,
    opt: torch.optim.Optimizer,
    comp_params: list[Tensor],
    cache: pv.StepCache,
    inv_var: Tensor,
    use_checkpoint: bool = True,
    phase: Any = None,
) -> dict[str, float]:
    """One step of `ref.decompose`'s main loop. The PPGD source gradient is read off `total.backward()` (sources
    are leaves; only the PPGD term depends on them, so grad/coeff_ppgd = ∂L_ppgd/∂r) instead of a separate
    autograd.grad pass: same values, one backward fewer."""
    ph = phase or _null
    dev = cache.embeds[0].device
    main_lr = ref.cosine_lr(step, cfg.n_steps, cfg.main_lr, cfg.main_lr_final_frac)
    ppgd_lr = ref.cosine_lr(step, cfg.n_steps, cfg.ppgd_lr, cfg.ppgd_lr_final_frac, cfg.ppgd_warmup_pct)
    for g in opt.param_groups:
        g["lr"] = main_lr
    with ph("target"):
        v_t, acts = pv.target_pass(stack, cache, wrappers)
        cache.v_target = v_t
    with ph("ci"), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        ci_lower, ci_upper, _ = ci_fn(acts, cache.valid)
    with ph("ppgd_warmup"):
        ppgd.pi_warmup(stack, wrappers, cache, ci_lower, inv_var, ppgd_lr, use_checkpoint)
    p = ref.anneal_p(step, cfg.n_steps, cfg.p_start, cfg.p_end)
    with ph("loss_forwards"):
        loss_faith = ref.faithfulness_loss(wrappers)
        loss_imp = pv.importance_minimality_loss(ci_upper, pv.module_valid(cache, wrappers), p, cfg.imp_eps, cfg.imp_beta)
        loss_stoch = pv.stochastic_recon_loss(stack, wrappers, cache, ci_lower, inv_var, use_checkpoint)
        loss_ppgd = ppgd.pi_recon_loss(stack, wrappers, cache, ci_lower, inv_var, use_checkpoint)
        total = cfg.coeff_faith * loss_faith + cfg.coeff_imp * loss_imp + cfg.coeff_stoch * loss_stoch + cfg.coeff_ppgd * loss_ppgd
    with ph("backward"):
        opt.zero_grad(set_to_none=True)
        for s in ppgd.sources.values():
            s.grad = None
        total.backward()
        ppgd_grads = {n: s.grad / cfg.coeff_ppgd for n, s in ppgd.sources.items()}  # type: ignore[operator]
        gnorm = torch.nn.utils.clip_grad_norm_(comp_params, cfg.grad_clip_components)
        opt.step()
        ppgd.external_step(ppgd_grads, ppgd_lr)
        for s in ppgd.sources.values():
            s.grad = None
    return {
        "loss/faith": loss_faith.item(),
        "loss/imp": loss_imp.item(),
        "loss/stoch": loss_stoch.item(),
        "loss/ppgd": loss_ppgd.item(),
        "loss/total": total.item(),
        "grad_norm_comp": float(gnorm),
        "lr/main": main_lr,
        "lr/ppgd": ppgd_lr,
        "p": p,
    }


# ---------------------------------------------------------------------------- data
def load_policy(device: str):
    from common import load_policy as _load

    policy, pre, _post, *_rest = _load("pi05", CKPT, "libero_spatial", n_action_steps=10, device=device)
    policy.eval()
    return policy, pre


def build_dataset(chunk: int):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata(DATASET_REPO, root=DATA_ROOT, revision=DATASET_REV)
    fps = meta.fps
    ds = LeRobotDataset(
        DATASET_REPO, root=DATA_ROOT, revision=DATASET_REV, delta_timestamps={"action": [i / fps for i in range(chunk)]}
    )
    return ds


def split_indices(ds, eval_frac: float, seed: int) -> tuple[list[int], list[int]]:
    import numpy as np

    ep = np.asarray(ds.hf_dataset.select_columns(["episode_index"]).to_pandas()["episode_index"])
    eval_eps = {int(e) for e in np.unique(ep) if pv.is_eval_episode(int(e), eval_frac, seed)}
    is_eval = np.isin(ep, sorted(eval_eps))
    return np.flatnonzero(~is_eval).tolist(), np.flatnonzero(is_eval).tolist()


def loader(ds, idx: list[int], batch: int, workers: int, seed: int, shuffle: bool) -> Iterator[dict[str, Any]]:
    from torch.utils.data import DataLoader, RandomSampler, Subset

    sub = Subset(ds, idx)
    g = torch.Generator().manual_seed(seed)
    while True:
        sampler = RandomSampler(sub, generator=g) if shuffle else None
        dl = DataLoader(sub, batch_size=batch, sampler=sampler, num_workers=workers, drop_last=True, persistent_workers=False)
        yield from dl
        if not shuffle:
            return


def to_cache(policy, pre, stack: pv.JointStack, batch: dict[str, Any], start: int, seed: int) -> pv.StepCache:
    cfg = policy.config
    obs = pre(batch)
    ep = batch["episode_index"].tolist()
    fr = batch["frame_index"].tolist()
    noise, t = pv.per_sample_noise_time(
        ep, fr, (cfg.chunk_size, cfg.max_action_dim), seed,
        cfg.time_sampling_beta_alpha, cfg.time_sampling_beta_beta, cfg.time_sampling_scale, cfg.time_sampling_offset,
    )
    dev = next(policy.parameters()).device
    return pv.prepare(policy, stack, obs, noise.to(dev), t.to(dev), start)


@torch.no_grad()
def calibrate_inv_var(policy, pre, stack, wrappers, batches: list[dict[str, Any]], start: int, seed: int) -> tuple[Tensor, Tensor]:
    """σ²_d: variance of the target velocity per action dim over every (sample, token) of `batches`."""
    vs = []
    for b in batches:
        c = to_cache(policy, pre, stack, b, start, seed)
        vs.append(pv.target_pass(stack, c, wrappers)[0].reshape(-1, stack.action_dim).float())
    var = torch.cat(vs).var(0, unbiased=False)
    return 1.0 / var, var


# ---------------------------------------------------------------------------- eval
def run_eval(stack, wrappers, ci_fn, cache: pv.StepCache, inv_var: Tensor, pgd_steps: int, use_checkpoint: bool) -> dict[str, float]:
    dev = cache.embeds[0].device
    v_t, acts = pv.target_pass(stack, cache, wrappers)
    cache.v_target = v_t
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        ci_lower, _, _ = ci_fn(acts, cache.valid)
    out = pv.eval_mask_strategies(stack, wrappers, cache, ci_lower, inv_var)
    out.update(pv.eval_l0(ci_lower, pv.module_valid(cache, wrappers)))
    out.update({k.replace("l0/", "l0_gt0.1/"): v for k, v in pv.eval_l0(ci_lower, pv.module_valid(cache, wrappers), 0.1).items()})
    if pgd_steps > 0:
        t0 = time.perf_counter()
        out.update(pv.eval_pgd_recon(stack, wrappers, cache, ci_lower, inv_var, 0.1, pgd_steps, use_checkpoint, read_out=[0, 5, 10]))
        out["pgd_eval_s"] = time.perf_counter() - t0
    return out


# ---------------------------------------------------------------------------- main
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="A", help="A | B | a layer spec like 'ae:16;vlm:3'")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--steps", type=int, default=200, help="steps run now")
    ap.add_argument("--schedule-steps", type=int, default=None, help="n_steps for lr/p schedules (default --steps)")
    ap.add_argument("--c-scale", type=float, default=1.0)
    ap.add_argument("--ci-d-model", type=int, default=1024)
    ap.add_argument("--ci-blocks", type=int, default=4)
    ap.add_argument("--ci-heads", type=int, default=8)
    ap.add_argument("--ci-mlp", type=int, default=4096)
    ap.add_argument("--warmup-steps", type=int, default=400)
    ap.add_argument("--coeff-imp", type=float, default=2e-4)
    ap.add_argument("--imp-beta", type=float, default=0.5)
    ap.add_argument("--coeff-faith", type=float, default=1e7)
    ap.add_argument("--main-lr", type=float, default=5e-5)
    ap.add_argument("--ppgd-lr", type=float, default=0.01)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-batch", type=int, default=None)
    ap.add_argument("--pgd-steps", type=int, default=20)
    ap.add_argument("--calib-batches", type=int, default=8)
    ap.add_argument("--profile-steps", type=int, default=3, help="steps with the per-phase sync profile (after step 0)")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--no-checkpoint", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=None, help="stop the loop (then eval) after this wall time")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    t_start = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    spec = pv.CONFIGS.get(args.config, args.config)
    layers = pv.parse_layers(spec)
    start = min(layers["vlm"] + layers["ae"])
    n_sched = args.schedule_steps or args.steps

    t0 = time.time()
    policy, pre = load_policy(args.device)
    stack = pv.JointStack.from_pi05(policy.model, policy.config.output_features["action"].shape[0])
    load_s = time.time() - t0
    specs = pv.module_specs(layers)
    wrappers = pv.install(policy.model, specs, lambda sp, di, do: pv.default_c(sp.kind, di, do, args.c_scale))
    c_per = {n: w.C for n, w in wrappers.items()}
    gd, mg = pv.ci_groups(wrappers)
    ci_cfg = pv.CIConfig(d_model=args.ci_d_model, n_blocks=args.ci_blocks, n_heads=args.ci_heads, mlp_hidden=args.ci_mlp, max_len=1024)
    ci_fn = pv.PiCITransformer(gd, mg, c_per, ci_cfg).to(dev)
    cfg = ref.Config(
        C_per_module=c_per, n_steps=n_sched, batch_size=args.batch, seq_len=0, seed=args.seed,
        main_lr=args.main_lr, faithfulness_warmup_steps=args.warmup_steps, coeff_faith=args.coeff_faith,
        coeff_imp=args.coeff_imp, imp_beta=args.imp_beta, ppgd_lr=args.ppgd_lr, ci_d_model=args.ci_d_model,
        ci_n_blocks=args.ci_blocks, ci_n_heads=args.ci_heads, ci_mlp_hidden=args.ci_mlp, pgd_eval_n_steps=args.pgd_steps,
    )
    meta = {
        "args": vars(args), "spec": spec, "start_layer": start, "C": c_per, "C_total": sum(c_per.values()),
        "ci": asdict(ci_cfg), "ref_config": {k: v for k, v in asdict(cfg).items() if k != "C_per_module"},
        "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu", "load_s": load_s,
    }
    print(f"[vpd] {spec}: {len(wrappers)} matrices, C_total {meta['C_total']}, start layer {start}", flush=True)

    # data
    ds = build_dataset(policy.config.chunk_size)
    train_idx, eval_idx = split_indices(ds, 0.1, args.seed)
    meta["n_train_frames"], meta["n_eval_frames"] = len(train_idx), len(eval_idx)
    train_it = loader(ds, train_idx, args.batch, args.workers, args.seed, shuffle=True)
    eb = args.eval_batch or args.batch
    import random

    rng = random.Random(args.seed + 1)
    eval_pick = sorted(rng.sample(eval_idx, eb))
    eval_batch = next(loader(ds, eval_pick, eb, 0, 0, shuffle=False))
    calib_pick = sorted(random.Random(args.seed + 2).sample(train_idx, args.calib_batches * args.batch))
    calib = list(loader(ds, calib_pick, args.batch, args.workers, 0, shuffle=False))
    t0 = time.time()
    inv_var, var = calibrate_inv_var(policy, pre, stack, wrappers, calib, start, args.seed)
    meta["velocity_var"] = var.tolist()
    meta["calib_s"] = time.time() - t0

    # faithfulness warmup
    rep0 = delta_report(wrappers)
    t0 = time.time()
    hist = faithfulness_warmup(wrappers, args.warmup_steps, cfg.faithfulness_warmup_lr)
    meta["warmup"] = {"hist": hist, "s": time.time() - t0, "before": rep0, "after": delta_report(wrappers)}
    print(f"[vpd] faithfulness warmup {args.warmup_steps} steps: {hist[0][1]:.3e} → {hist[-1][1]:.3e} ({meta['warmup']['s']:.1f}s)", flush=True)

    # memory statics
    comp_params = [p for w in wrappers.values() for p in (w.V, w.U)]
    seq = {"vlm": 0, "ae": 0}
    cache0 = to_cache(policy, pre, stack, eval_batch if eb == args.batch else next(train_it), start, args.seed)
    seq = {s: cache0.valid[s].shape[1] for s in pv.STREAMS}
    ppgd = pv.PiPersistentPGD(wrappers, seq, args.batch, dev, cfg)
    opt = torch.optim.AdamW(comp_params + list(ci_fn.parameters()), lr=cfg.main_lr, weight_decay=0.0)
    bsc = {s: args.batch * seq[s] * sum(c for n, c in c_per.items() if n.startswith(s)) * 4 for s in pv.STREAMS}
    meta["static_bytes"] = {
        "model_params": pv.param_bytes(p for p in policy.parameters()) + sum(w.W_target.numel() * w.W_target.element_size() for w in wrappers.values()),
        "component_params_x4(param,grad,adam m,v)": 4 * pv.param_bytes(comp_params),
        "ci_params_x4": 4 * pv.param_bytes(ci_fn.parameters()),
        "ppgd_state(src,m,v)": ppgd.state_bytes(),
        "one_[B,S,C]_fp32_tensor_vlm": bsc["vlm"],
        "one_[B,S,C]_fp32_tensor_ae": bsc["ae"],
    }
    meta["valid_positions_mean"] = {s: cache0.valid[s].float().sum(1).mean().item() for s in pv.STREAMS}
    del cache0
    (out / "config.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")

    use_ck = not args.no_checkpoint
    log = (out / "log.jsonl").open("w")
    evals = (out / "evals.jsonl").open("w")
    step_times, data_times, profiles = [], [], []
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    step = 0
    for step in range(args.steps):
        td = time.perf_counter()
        batch = next(train_it)
        cache = to_cache(policy, pre, stack, batch, start, args.seed)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        prof = Phases(dev, enabled=1 <= step <= args.profile_steps)
        m = train_step(step, cfg, stack, wrappers, ci_fn, ppgd, opt, comp_params, cache, inv_var, use_ck, prof if prof.enabled else None)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        data_times.append(t1 - td)
        step_times.append(t2 - t1)
        if prof.enabled:
            profiles.append({"step": step, "time_s": prof.t, "peak_bytes": prof.peak, "base_bytes": prof.base})
        if not all(math.isfinite(v) for v in m.values()):
            print(f"[vpd] non-finite at step {step}: {m}", flush=True)
        if step % args.log_every == 0 or step == args.steps - 1:
            row = {"step": step, **m, "step_s": t2 - t1, "data_s": t1 - td}
            if dev.type == "cuda":
                row["peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        last = step == args.steps - 1
        over = args.max_minutes is not None and (time.time() - t_start) / 60 > args.max_minutes
        if (step > 0 and step % args.eval_every == 0) or last or over:
            ec = to_cache(policy, pre, stack, eval_batch, start, args.seed)
            ev = run_eval(stack, wrappers, ci_fn, ec, inv_var, args.pgd_steps if (last or over) else 0, use_ck)
            ev["step"] = step
            evals.write(json.dumps(ev) + "\n")
            evals.flush()
            print("[eval] " + " ".join(f"{k}={v:.4g}" for k, v in ev.items() if not k.startswith("l0/") or "total" in k), flush=True)
            del ec
        if over:
            print(f"[vpd] --max-minutes reached at step {step}", flush=True)
            break
    log.close()
    evals.close()
    import statistics

    st = step_times[2:] or step_times
    summary = {
        **{k: meta[k] for k in ("spec", "C_total", "start_layer", "gpu", "static_bytes", "valid_positions_mean")},
        "batch": args.batch,
        "steps_done": step + 1,
        "step_s_median": statistics.median(st),
        "step_s_mean": statistics.fmean(st),
        "data_s_median": statistics.median(data_times[2:] or data_times),
        "peak_gb": torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else None,
        "phase_profile": profiles,
        "warmup": {"s": meta["warmup"]["s"], "first": meta["warmup"]["hist"][0], "last": meta["warmup"]["hist"][-1]},
        "final_eval": ev,
        "wall_s": time.time() - t_start,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    print(f"[vpd] done: {summary['steps_done']} steps, median {summary['step_s_median']:.2f}s/step, peak {summary['peak_gb']} GB", flush=True)


if __name__ == "__main__":
    main()
