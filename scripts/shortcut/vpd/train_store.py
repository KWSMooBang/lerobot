"""VPD on config A from expert-only input stores (vpd_store.py): the stage-2 sweep and main run.

    scripts/shortcut/vpd/run_gpu.sh sweep_2e-5 .venv312/bin/python scripts/shortcut/vpd/train_store.py \
        --coeff-imp 2e-5 --steps 5000 --batch 16 --out /data0/.../vpd/stage2/sweep/imp2e-5

Same method and losses as train.py (`train.train_step`); only the data path differs: each step reads B stored
observations (prefetched in a thread) and every forward runs the expert stream from layer `start` with the cached
VLM keys/values. Final eval (`--final-eval-sets`) runs on every listed store, in chunks of --eval-batch
observations: D for the mask strategies, CI-L0, fresh PGD (one shared source per chunk, read-outs 20/40/80/160),
and the fast-path gap (expert-only target vs the stored joint-path velocity). Writes ckpt.pt (V, U, CI function).
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import statistics
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import nano_param_decomp_run as ref  # noqa: E402
import pi05_vpd as pv  # noqa: E402
import train as tr  # noqa: E402
import vpd_store as vs  # noqa: E402

STORES = Path("/data0/woosung/datasets/VLA-shortcut-exps/vpd/stores")
EVAL_SETS = ["heldout", "goal_train", "cand31_new", "cand31_fallback", "basket", "l90_lscene"]


class Prefetch:
    """Background thread: random batches (seeded, with replacement across epochs) as host arrays."""

    def __init__(self, store: vs.Store, batch: int, seed: int, depth: int = 4) -> None:
        self.store, self.batch = store, batch
        self.rng = np.random.default_rng(seed)
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.perm = self.rng.permutation(len(store))
        self.pos = 0
        self.epoch = 0
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _next_idx(self) -> np.ndarray:
        if self.pos + self.batch > len(self.perm):
            self.perm = self.rng.permutation(len(self.store))
            self.pos = 0
            self.epoch += 1
        idx = np.sort(self.perm[self.pos : self.pos + self.batch])
        self.pos += self.batch
        return idx

    def _run(self) -> None:
        while True:
            self.q.put(self.store.host_batch(self._next_idx()))

    def get(self) -> dict[str, np.ndarray]:
        return self.q.get()


@torch.no_grad()
def calibrate(store: vs.Store, stack, wrappers, n: int, dev) -> tuple[Tensor, Tensor]:
    vsl = []
    for lo in range(0, n, 64):
        c = store.to_cache(store.host_batch(np.arange(lo, min(n, lo + 64))), dev)
        vsl.append(pv.target_pass(stack, c, wrappers)[0].reshape(-1, stack.action_dim).float())
    var = torch.cat(vsl).var(0, unbiased=False)
    return 1.0 / var, var


def eval_store(store: vs.Store, stack, wrappers, ci_fn, inv_var, dev, eval_batch: int, n_max: int, pgd_ladder: list[int],
               seed: int = 0, order: np.ndarray | None = None) -> dict[str, Any]:
    """Mean over chunks (weighted by size) of the per-chunk metrics. `order`: observation order (chunk composition);
    default the store order (replay stores are grouped by episode)."""
    n = min(len(store), n_max)
    order = np.arange(len(store)) if order is None else np.asarray(order)
    torch.manual_seed(seed)
    acc: dict[str, float] = {}
    tot = 0
    gap_max = 0.0
    for lo in range(0, n, eval_batch):
        hb = store.host_batch(np.sort(order[lo : min(n, lo + eval_batch)]))
        c = store.to_cache(hb, dev)
        B = c.batch
        v_t, acts = pv.target_pass(stack, c, wrappers)
        c.v_target = v_t
        vref = torch.from_numpy(hb["vref"]).to(dev)
        gap_max = max(gap_max, (v_t - vref).abs().max().item())
        m: dict[str, float] = {"D_fastpath_vs_joint": pv.velocity_divergence(v_t, vref, inv_var).item()}
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            ci_lower, _, _ = ci_fn(acts, c.valid)
        m.update(pv.eval_mask_strategies(stack, wrappers, c, ci_lower, inv_var))
        valid = pv.module_valid(c, wrappers)
        m.update(pv.eval_l0(ci_lower, valid))
        m.update({k.replace("l0/", "l0_gt0.1/"): v for k, v in pv.eval_l0(ci_lower, valid, 0.1).items()})
        if pgd_ladder:
            top = max(pgd_ladder)
            m.update(pv.eval_pgd_recon(stack, wrappers, c, ci_lower, inv_var, 0.1, top, True, read_out=[s for s in pgd_ladder if s < top]))
        for k, v in m.items():
            acc[k] = acc.get(k, 0.0) + v * B
        tot += B
    out: dict[str, Any] = {k: v / tot for k, v in acc.items()}
    out["n"] = tot
    out["maxabs_fastpath_vs_joint"] = gap_max
    out.pop("maxabs_ones_with_delta", None)
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="A")
    ap.add_argument("--stores", default=str(STORES))
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--schedule-steps", type=int, default=None)
    ap.add_argument("--coeff-imp", type=float, default=2e-4)
    ap.add_argument("--imp-beta", type=float, default=0.5)
    ap.add_argument("--coeff-faith", type=float, default=1e7)
    ap.add_argument("--main-lr", type=float, default=5e-5)
    ap.add_argument("--ppgd-lr", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=400)
    ap.add_argument("--ci-d-model", type=int, default=1024)
    ap.add_argument("--ci-blocks", type=int, default=4)
    ap.add_argument("--ci-heads", type=int, default=8)
    ap.add_argument("--ci-mlp", type=int, default=4096)
    ap.add_argument("--calib-n", type=int, default=512)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-n", type=int, default=128, help="heldout observations in the periodic eval")
    ap.add_argument("--eval-batch", type=int, default=64)
    ap.add_argument("--periodic-pgd", type=int, default=20)
    ap.add_argument("--final-eval-sets", default="heldout")
    ap.add_argument("--final-eval-n", type=int, default=512)
    ap.add_argument("--pgd-ladder", default="20,40,80,160")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--out", required=True)
    return ap.parse_args(argv)


def save_ckpt(path: Path, wrappers, ci_fn, step: int, meta: dict[str, Any]) -> None:
    torch.save({
        "step": step,
        "V": {n: w.V.detach().cpu() for n, w in wrappers.items()},
        "U": {n: w.U.detach().cpu() for n, w in wrappers.items()},
        "ci_fn": {k: v.cpu() for k, v in ci_fn.state_dict().items()},
        "meta": meta,
    }, path)


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    t_start = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    layers = pv.parse_layers(pv.CONFIGS.get(a.config, a.config))
    n_sched = a.schedule_steps or a.steps

    policy, _pre = tr.load_policy(a.device)
    stack = pv.JointStack.from_pi05(policy.model, policy.config.output_features["action"].shape[0])
    wrappers = pv.install(policy.model, pv.module_specs(layers), lambda sp, di, do: pv.default_c(sp.kind, di, do))
    c_per = {n: w.C for n, w in wrappers.items()}
    gd, mg = pv.ci_groups(wrappers)
    ci_cfg = pv.CIConfig(d_model=a.ci_d_model, n_blocks=a.ci_blocks, n_heads=a.ci_heads, mlp_hidden=a.ci_mlp, max_len=1024)
    ci_fn = pv.PiCITransformer(gd, mg, c_per, ci_cfg).to(dev)
    cfg = ref.Config(
        C_per_module=c_per, n_steps=n_sched, batch_size=a.batch, seq_len=0, seed=a.seed, main_lr=a.main_lr,
        faithfulness_warmup_steps=a.warmup_steps, coeff_faith=a.coeff_faith, coeff_imp=a.coeff_imp, imp_beta=a.imp_beta,
        ppgd_lr=a.ppgd_lr, ci_d_model=a.ci_d_model, ci_n_blocks=a.ci_blocks, ci_n_heads=a.ci_heads, ci_mlp_hidden=a.ci_mlp,
    )
    train_store = vs.Store(Path(a.stores) / f"{a.config}_train")
    held = vs.Store(Path(a.stores) / f"{a.config}_heldout")
    if train_store.start != min(layers["ae"]):
        raise SystemExit("store start layer != config start layer")
    inv_var, var = calibrate(train_store, stack, wrappers, a.calib_n, dev)
    hist = tr.faithfulness_warmup(wrappers, a.warmup_steps, cfg.faithfulness_warmup_lr)
    meta = {"args": vars(a), "C": c_per, "ci": asdict(ci_cfg), "velocity_var": var.tolist(), "warmup": hist,
            "ref_config": {k: v for k, v in asdict(cfg).items() if k != "C_per_module"}, "n_train": len(train_store),
            "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"}
    (out / "config.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    print(f"[vpd-store] {len(train_store)} train obs, warmup Δ-L2 {hist[0][1]:.2e} → {hist[-1][1]:.2e}", flush=True)

    comp = [p for w in wrappers.values() for p in (w.V, w.U)]
    ppgd = pv.PiPersistentPGD(wrappers, {"vlm": 0, "ae": policy.config.chunk_size}, a.batch, dev, cfg)
    opt = torch.optim.AdamW(comp + list(ci_fn.parameters()), lr=cfg.main_lr, weight_decay=0.0)
    pf = Prefetch(train_store, a.batch, a.seed)
    log = (out / "log.jsonl").open("a")
    evals = (out / "evals.jsonl").open("a")
    times, waits = [], []
    step = 0
    for step in range(a.steps):
        tw = time.perf_counter()
        hb = pf.get()
        cache = train_store.to_cache(hb, dev)
        t1 = time.perf_counter()
        m = tr.train_step(step, cfg, stack, wrappers, ci_fn, ppgd, opt, comp, cache, inv_var, True)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        waits.append(t1 - tw)
        times.append(t2 - t1)
        if not all(math.isfinite(v) for v in m.values()):
            print(f"[vpd-store] non-finite at step {step}: {m}", flush=True)
            break
        if step % a.log_every == 0 or step == a.steps - 1:
            row = {"step": step, **m, "step_s": t2 - t1, "wait_s": t1 - tw, "epoch": pf.epoch}
            if dev.type == "cuda":
                row["peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
            log.write(json.dumps(row) + "\n")
            log.flush()
        over = a.max_hours is not None and (time.time() - t_start) / 3600 > a.max_hours
        if (step > 0 and step % a.eval_every == 0) or step == a.steps - 1 or over:
            ladder = [a.periodic_pgd] if a.periodic_pgd else []
            ev = eval_store(held, stack, wrappers, ci_fn, inv_var, dev, a.eval_batch, a.eval_n, ladder)
            ev["step"] = step
            evals.write(json.dumps(ev) + "\n")
            evals.flush()
            print(f"[eval] step {step}: " + " ".join(f"{k}={v:.4g}" for k, v in ev.items()
                                                    if k.startswith(("D_", "PGD", "l0/total_ae", "l0_gt0.1/total_ae"))), flush=True)
        if a.save_every and step > 0 and step % a.save_every == 0:
            save_ckpt(out / "ckpt.pt", wrappers, ci_fn, step, meta)
        if over:
            print(f"[vpd-store] --max-hours reached at step {step}", flush=True)
            break
    save_ckpt(out / "ckpt.pt", wrappers, ci_fn, step, meta)
    log.close()
    evals.close()
    ladder = [int(x) for x in a.pgd_ladder.split(",") if x]
    final: dict[str, Any] = {}
    for s in [x for x in a.final_eval_sets.split(",") if x]:
        t0 = time.time()
        st = vs.Store(Path(a.stores) / f"{a.config}_{s}")
        final[s] = eval_store(st, stack, wrappers, ci_fn, inv_var, dev, a.eval_batch, a.final_eval_n, ladder)
        final[s]["eval_s"] = time.time() - t0
        print(f"[final] {s}: " + " ".join(f"{k}={v:.4g}" for k, v in final[s].items()
                                          if k.startswith(("D_", "PGD", "l0/total_ae", "l0_gt0.1/total_ae", "max"))), flush=True)
    st_t = times[2:] or times
    summary = {"steps_done": step + 1, "step_s_median": statistics.median(st_t), "wait_s_median": statistics.median(waits[2:] or waits),
               "epochs": pf.epoch + pf.pos / len(train_store), "peak_gb": torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else None,
               "final": final, "wall_s": time.time() - t_start, "coeff_imp": a.coeff_imp}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    print(f"[vpd-store] done {step + 1} steps, {summary['step_s_median']:.3f} s/step, wait {summary['wait_s_median']:.4f} s", flush=True)


if __name__ == "__main__":
    main()
