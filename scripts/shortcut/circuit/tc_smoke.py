"""Circuit tracing phase 1 smoke: per-token MLP (input, output) pairs from π0.5 inference → TopK transcoders.

Collection: forward hooks on `layers[L].mlp` of PaliGemma (prefix, once per inference) and of the action expert
(once per denoising step) during `predict_action_chunk` (bf16, as deployed). The hook input is the normed residual
x̃ (adaRMS-modulated on the action expert), the hook output the MLP output y. Padded prefix positions (empty third
camera, text padding) are dropped. Action-expert tokens carry their t = 1 − k/10.

Training: one transcoder per (layer, variant): VLM layer `--pg-layer` (no FiLM), action-expert layer `--ae-layer`
with and without FiLM. Held-out episodes give nMSE (overall, per token group / per step), L0, dead fraction.
Outputs timing so the full 35-layer run can be estimated.

Usage: PYTHONPATH=src <venv>/bin/python scripts/shortcut/circuit/tc_smoke.py --gpu 1 --out <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SHORTCUT = HERE.parent
for p in (str(HERE), str(SHORTCUT), str(SHORTCUT / "sae"), str(SHORTCUT / "train")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import numpy as np  # noqa: E402

GROUP_NAMES = ["cam1", "cam2", "cam3", "text"]


def pick_episodes(table: Any, n_train: int, n_eval: int, seed: int) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(seed)
    tr, ev = [], []
    suites = sorted(table["suite"].unique())
    for s in suites:
        eps = table.loc[table["suite"] == s, "episode_index"].to_numpy()
        rng.shuffle(eps)
        ev += eps[: n_eval // len(suites)].tolist()
        tr += eps[n_eval // len(suites) : n_eval // len(suites) + n_train // len(suites)].tolist()
    return sorted(tr), sorted(ev)


def collect(args: Any, policy: Any, pre: Any, ds: Any, picks: list[int]) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader, Subset

    model = policy.model
    pwe = model.paligemma_with_expert
    lm_mlp = pwe.paligemma.model.language_model.layers[args.pg_layer].mlp
    ae_mlp = pwe.gemma_expert.model.layers[args.ae_layer].mlp
    st: dict[str, Any] = {"pad": None, "k": 0, "ep": None}
    buf: dict[str, list] = {k: [] for k in ("pg_x", "pg_y", "pg_g", "pg_e", "ae_x", "ae_y", "ae_t", "ae_e")}
    orig_embed = model.embed_prefix

    def embed_wrapped(*a: Any, **kw: Any) -> Any:
        out = orig_embed(*a, **kw)
        st["pad"], st["k"] = out[1], 0
        return out

    def pg_hook(_m: Any, inp: tuple, out: Any) -> None:
        pad = st["pad"]
        x, y = inp[0], out
        pos = torch.arange(pad.shape[1], device=pad.device)[None].expand_as(pad)
        g = torch.clamp(pos // 256, max=3)  # 0 cam1, 1 cam2, 2 cam3 (padding), 3 text
        buf["pg_x"].append(x[pad].to(torch.bfloat16).cpu())
        buf["pg_y"].append(y[pad].to(torch.bfloat16).cpu())
        buf["pg_g"].append(g[pad].to(torch.int8).cpu())
        buf["pg_e"].append(st["ep"][:, None].expand(pad.shape)[pad.cpu()])

    def ae_hook(_m: Any, inp: tuple, out: Any) -> None:
        x, y = inp[0], out
        t = 1.0 - st["k"] / model.config.num_inference_steps
        st["k"] += 1
        buf["ae_x"].append(x.reshape(-1, x.shape[-1]).to(torch.bfloat16).cpu())
        buf["ae_y"].append(y.reshape(-1, y.shape[-1]).to(torch.bfloat16).cpu())
        buf["ae_t"].append(torch.full((x.shape[0] * x.shape[1],), t, dtype=torch.float32))
        buf["ae_e"].append(st["ep"].repeat_interleave(x.shape[1]))

    model.embed_prefix = embed_wrapped
    hs = [lm_mlp.register_forward_hook(pg_hook), ae_mlp.register_forward_hook(ae_hook)]
    try:
        dl = DataLoader(Subset(ds, picks), batch_size=args.batch, num_workers=8)
        for bi, batch in enumerate(dl):
            st["ep"] = batch["episode_index"].long()
            with torch.inference_mode():
                policy.predict_action_chunk(pre(batch))
            if bi % 20 == 0:
                print(f"[collect] batch {bi}/{len(dl)}", flush=True)
    finally:
        for h in hs:
            h.remove()
        model.embed_prefix = orig_embed
    return {k: torch.cat(v) for k, v in buf.items()}


def train_one(name: str, cfg: Any, data: dict[str, Any], ev: dict[str, Any], args: Any, out: Path) -> dict[str, Any]:
    import torch
    from transcoder import Transcoder

    x, y, t = data["x"].pin_memory(), data["y"].pin_memory(), data.get("t")  # stays on the CPU
    tc = Transcoder(cfg, seed=0).cuda()
    sub = torch.randperm(x.shape[0])[:200_000]
    tc.init_stats(x[sub].cuda(), y[sub].cuda())
    opt = torch.optim.Adam(tc.parameters(), lr=args.lr, betas=(0.9, 0.999))
    warm, decay_from = 500, int(args.steps * 0.7)

    def lr_at(s: int) -> float:
        if s < warm:
            return (s + 1) / warm
        if s < decay_from:
            return 1.0
        return max(0.0, (args.steps - s) / (args.steps - decay_from))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    ev_var = ev["y"].float().var(0).sum()
    log, t0 = [], time.time()
    torch.cuda.synchronize()
    for s in range(args.steps):
        idx = torch.randint(0, x.shape[0], (args.bs,))
        xb, yb = x[idx].cuda(non_blocking=True), y[idx].cuda(non_blocking=True)
        loss, m = tc.loss(xb, yb, None if t is None else t[idx].cuda(non_blocking=True))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (s + 1) % args.eval_every == 0 or s + 1 == args.steps:
            torch.cuda.synchronize()
            e = tc.evaluate(ev["x"], ev["y"], ev.get("t"))
            row = dict(step=s + 1, tokens=(s + 1) * args.bs, train_nmse=m["nmse"], dead_frac=m["dead_frac"],
                       eval_nmse=float(e["se"].mean() / ev_var), l0=float(e["l0"].float().mean()),
                       sec=time.time() - t0)
            log.append(row)
            print(f"[{name}] {row}", flush=True)
    sec_per_step = (time.time() - t0) / args.steps
    e = tc.evaluate(ev["x"], ev["y"], ev.get("t"))
    res: dict[str, Any] = dict(name=name, sec_per_step=sec_per_step, final=log[-1], log=log, n_train=int(x.shape[0]))
    if "g" in ev:
        res["eval_nmse_by_group"] = {
            GROUP_NAMES[g]: float(e["se"][ev["g"] == g].mean() / ev_var) for g in np.unique(ev["g"].numpy())
        }
        res["eval_fve_by_group"] = {
            GROUP_NAMES[g]: float(1 - e["se"][ev["g"] == g].mean() / ev["y"][ev["g"] == g].float().var(0).sum())
            for g in np.unique(ev["g"].numpy())
        }
    if "t" in ev:
        res["eval_nmse_by_t"] = {
            f"{tv:.1f}": float(e["se"][ev["t"] == tv].mean() / ev_var) for tv in sorted(set(ev["t"].tolist()))
        }
    tc.save(out / name, {"result": {k: v for k, v in res.items() if k != "log"}})
    (out / f"{name}_log.jsonl").write_text("\n".join(json.dumps(r) for r in log))
    del tc, opt
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="pi05lib")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--pg-layer", type=int, default=8)
    ap.add_argument("--ae-layer", type=int, default=12)
    ap.add_argument("--n-train-eps", type=int, default=120)
    ap.add_argument("--n-eval-eps", type=int, default=20)
    ap.add_argument("--train-frames", type=int, default=25, help="frames per training episode")
    ap.add_argument("--eval-frames", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16, help="inference batch for collection")
    ap.add_argument("--expansion", type=int, default=16)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs", default="pg,ae_film,ae_nofilm", help="subset of pg, ae_film, ae_nofilm")
    ap.add_argument("--subsets", default="", help="train-episode counts for the data-scaling probe, e.g. 30,60")
    ap.add_argument("--subset-runs", default="pg,ae_film")
    ap.add_argument("--subset-steps", type=int, default=7500)
    ap.add_argument("--out-root", default=os.environ.get("SC_OUT_ROOT", "/outputs/VLA-shortcut-exps"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import torch
    from collect import dataset_source, episode_table, gpu_lock, resolve_model
    from transcoder import TCConfig

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    t_all = time.time()
    res: dict[str, Any] = {"args": vars(args)}
    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)  # GPU 1: explicit instruction for this task
        from common import load_policy

        table = episode_table(Path(args.out_root))
        tr_eps, ev_eps = pick_episodes(table, args.n_train_eps, args.n_eval_eps, args.seed)
        res["train_episodes"], res["eval_episodes"] = tr_eps, ev_eps
        m = resolve_model(args.model, Path(args.out_root))
        policy, pre, *_ = load_policy("pi05", m["ckpt"], "libero_spatial", 10, "cuda", m["adapter"])
        res["gpu"] = torch.cuda.get_device_name(0)
        repo, root, rev = dataset_source(Path(args.out_root))

        def frames_of(eps: list[int], n: int) -> tuple[Any, list[int]]:
            ds = LeRobotDataset(repo, root=root, revision=rev, episodes=eps)
            cols = ds.hf_dataset.select_columns(["episode_index", "frame_index"]).to_pandas()
            picks = []
            for _e, grp in cols.groupby("episode_index"):
                ii = grp.index.to_numpy()
                picks += ii[np.linspace(0, len(ii) - 1, n).round().astype(int)].tolist()
            return ds, picks

        t0 = time.time()
        ds_tr, p_tr = frames_of(tr_eps, args.train_frames)
        tr = collect(args, policy, pre, ds_tr, p_tr)
        t_collect_tr = time.time() - t0
        ds_ev, p_ev = frames_of(ev_eps, args.eval_frames)
        ev = collect(args, policy, pre, ds_ev, p_ev)
        res["collect"] = dict(
            train_frames=len(p_tr), eval_frames=len(p_ev), sec_train=t_collect_tr, sec_per_frame=t_collect_tr / len(p_tr),
            pg_tokens_train=int(tr["pg_x"].shape[0]), ae_tokens_train=int(tr["ae_x"].shape[0]),
            pg_tokens_eval=int(ev["pg_x"].shape[0]), ae_tokens_eval=int(ev["ae_x"].shape[0]),
        )
        print("[collect]", res["collect"], flush=True)
        d_pg, d_ae = tr["pg_x"].shape[1], tr["ae_x"].shape[1]
        policy.to("cpu")
        del policy
        import gc

        gc.collect()
        torch.cuda.empty_cache()

        runs = [
            ("pg", f"pg{args.pg_layer:02d}", TCConfig(d_pg, d_pg, args.expansion * d_pg, args.k),
             {"x": tr["pg_x"], "y": tr["pg_y"], "e": tr["pg_e"]}, {"x": ev["pg_x"], "y": ev["pg_y"], "g": ev["pg_g"].long()}),
            ("ae_film", f"ae{args.ae_layer:02d}_film", TCConfig(d_ae, d_ae, args.expansion * d_ae, args.k, film=True),
             {"x": tr["ae_x"], "y": tr["ae_y"], "t": tr["ae_t"], "e": tr["ae_e"]},
             {"x": ev["ae_x"], "y": ev["ae_y"], "t": ev["ae_t"]}),
            ("ae_nofilm", f"ae{args.ae_layer:02d}_nofilm", TCConfig(d_ae, d_ae, args.expansion * d_ae, args.k, film=False),
             {"x": tr["ae_x"], "y": tr["ae_y"], "e": tr["ae_e"]}, {"x": ev["ae_x"], "y": ev["ae_y"], "t": ev["ae_t"]}),
        ]
        res["runs"] = {}
        sel = set(args.runs.split(","))
        for key, name, cfg, data, evd in runs:
            if key in sel:
                r = train_one(name, cfg, {k: v for k, v in data.items() if k != "e"}, evd, args, out)
                res["runs"][name] = {k: v for k, v in r.items() if k != "log"}
        # data-scaling probe: same transcoder on fewer training episodes (fewer steps; eval plateaus early)
        subsets = [int(x) for x in args.subsets.split(",") if x]
        if subsets:
            full_steps = args.steps
            args.steps = args.subset_steps
            rng = np.random.default_rng(args.seed + 1)
            for key, name, cfg, data, evd in runs:
                if key not in set(args.subset_runs.split(",")):
                    continue
                for n in subsets:
                    keep = torch.from_numpy(rng.permutation(np.array(tr_eps))[:n])
                    msk = torch.isin(data["e"], keep)
                    d = {k: v[msk] for k, v in data.items() if k != "e"}
                    r = train_one(f"{name}_e{n}", cfg, d, evd, args, out)
                    res["runs"][f"{name}_e{n}"] = {k: v for k, v in r.items() if k != "log"}
            args.steps = full_steps
    res["wall_s"] = time.time() - t_all
    (out / "results.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("collect", "wall_s")}, indent=1))
    for n, r in res["runs"].items():
        print(n, json.dumps({k: v for k, v in r.items() if k not in ("final",)}, default=str)[:600])


if __name__ == "__main__":
    main()
