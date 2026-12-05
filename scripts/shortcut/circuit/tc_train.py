"""Circuit tracing phase 1: train every per-layer transcoder of π0.5 (pi05lib), collecting on the fly.

Storing (MLP input, MLP output) pairs of all layers would take TBs, so each *group* of layers streams the
training frames once in chunks: run the policy (bf16, as deployed) with hooks on the group's MLPs, buffer the
chunk's token pairs in RAM, train every transcoder of the group on that chunk (one pass, shuffled), repeat.

Data: HuggingFaceVLA/libero, all four suites. Held-out episodes = the smoke's evaluation set (`pick_episodes`
seed 0, 20 episodes, 5 per suite); every other episode is training data, `--frames-per-ep` evenly spaced
frames each, shuffled globally (seed) so every chunk mixes episodes and suites.

Groups (`--groups`, ';'-separated, run in order): "ae:0-17" (action expert, FiLM transcoders, all at once) or
"pg:0,1" (PaliGemma layers; collection stops after the deepest layer of the group). Resumable: progress and
optimizer state are checkpointed every `--ckpt-every` chunks under <out>/<layer>/ckpt.

Several processes (one per GPU) can share one `--groups` list: each group is claimed by the first process
that reaches it (<out>/claims/), so a GPU that frees up late just takes the remaining groups.

Usage (detached, one process per GPU):
  PYTHONPATH=src setsid nohup <venv>/bin/python scripts/shortcut/circuit/tc_train.py --gpu 2 \
      --groups "ae:0-17;pg:10,11" --out <dir> > <log> 2>&1 &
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


class StopPrefix(Exception):  # noqa: N818 (control flow: the group's deepest prefix layer is done)
    pass


def parse_groups(spec: str) -> list[tuple[str, list[int]]]:
    out = []
    for g in spec.split(";"):
        fam, layers = g.split(":")
        ids: list[int] = []
        for part in layers.split(","):
            if "-" in part:
                a, b = part.split("-")
                ids += list(range(int(a), int(b) + 1))
            else:
                ids.append(int(part))
        assert fam in ("pg", "ae"), fam
        out.append((fam, ids))
    return out


class Collector:
    """Hooks on the MLPs of one group; `run(batches)` returns {layer: dict of CPU tensors}."""

    def __init__(self, policy: Any, fam: str, layers: list[int]):
        import torch

        self.torch = torch
        self.policy, self.fam, self.layers = policy, fam, layers
        self.model = policy.model
        pwe = self.model.paligemma_with_expert
        self.mods = (
            pwe.paligemma.model.language_model.layers if fam == "pg" else pwe.gemma_expert.model.layers
        )
        self.st: dict[str, Any] = {}

    def run(self, loader: Any) -> dict[int, dict[str, Any]]:
        torch = self.torch
        buf: dict[int, dict[str, list]] = {L: {"x": [], "y": [], "g": [], "t": []} for L in self.layers}
        st = self.st
        orig_embed = self.model.embed_prefix
        n_steps = self.model.config.num_inference_steps
        deepest = max(self.layers)

        def embed_wrapped(*a: Any, **kw: Any) -> Any:
            out = orig_embed(*a, **kw)
            st["pad"] = out[1]
            st["k"] = {L: 0 for L in self.layers}
            return out

        def hook_for(L: int) -> Any:
            def pg_hook(_m: Any, inp: tuple, out: Any) -> None:
                pad = st["pad"]
                pos = torch.arange(pad.shape[1], device=pad.device)[None].expand_as(pad)
                buf[L]["x"].append(inp[0][pad].to(torch.bfloat16).cpu())
                buf[L]["y"].append(out[pad].to(torch.bfloat16).cpu())
                buf[L]["g"].append(torch.clamp(pos // 256, max=3)[pad].to(torch.int8).cpu())
                if L == deepest:
                    raise StopPrefix

            def ae_hook(_m: Any, inp: tuple, out: Any) -> None:
                x = inp[0]
                t = 1.0 - st["k"][L] / n_steps
                st["k"][L] += 1
                buf[L]["x"].append(x.reshape(-1, x.shape[-1]).to(torch.bfloat16).cpu())
                buf[L]["y"].append(out.reshape(-1, out.shape[-1]).to(torch.bfloat16).cpu())
                buf[L]["t"].append(torch.full((x.shape[0] * x.shape[1],), t, dtype=torch.float32))

            return pg_hook if self.fam == "pg" else ae_hook

        self.model.embed_prefix = embed_wrapped
        hs = [self.mods[L].mlp.register_forward_hook(hook_for(L)) for L in self.layers]
        try:
            for batch in loader:
                with torch.inference_mode():
                    try:
                        self.policy.predict_action_chunk(self.pre(batch))
                    except StopPrefix:
                        pass
        finally:
            for h in hs:
                h.remove()
            self.model.embed_prefix = orig_embed
        return {L: {k: torch.cat(v) for k, v in d.items() if v} for L, d in buf.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--model", default="pi05lib")
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--frames-per-ep", type=int, default=40)
    ap.add_argument("--eval-frames", type=int, default=10)
    ap.add_argument("--n-eval-eps", type=int, default=20)
    ap.add_argument("--chunk-frames", type=int, default=0, help="0: 2000 for pg groups, 1000 for ae groups")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--expansion", type=int, default=16)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ckpt-every", type=int, default=5)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--max-frames", type=int, default=0, help="debug: cap the training frames")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-root", default=os.environ.get("SC_OUT_ROOT", "/outputs/VLA-shortcut-exps"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import torch
    from collect import dataset_source, episode_table, gpu_lock, resolve_model
    from tc_smoke import pick_episodes
    from torch.utils.data import DataLoader, Subset
    from transcoder import TCConfig, Transcoder

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)  # GPUs 1, 2: explicit instruction for this task
        from common import load_policy

        table = episode_table(Path(args.out_root))
        _tr, ev_eps = pick_episodes(table, 120, args.n_eval_eps, args.seed)  # same eval set as the smoke
        tr_eps = sorted(set(table["episode_index"].tolist()) - set(ev_eps))
        m = resolve_model(args.model, Path(args.out_root))
        policy, pre, *_ = load_policy("pi05", m["ckpt"], "libero_spatial", 10, "cuda", m["adapter"])
        repo, root, rev = dataset_source(Path(args.out_root))
        ds = LeRobotDataset(repo, root=root, revision=rev)
        cols = ds.hf_dataset.select_columns(["episode_index", "frame_index"]).to_pandas()

        def frames_of(eps: list[int], n: int) -> list[int]:
            picks: list[int] = []
            sub = cols[cols["episode_index"].isin(eps)]
            for _e, grp in sub.groupby("episode_index"):
                ii = grp.index.to_numpy()
                picks += ii[np.linspace(0, len(ii) - 1, min(n, len(ii))).round().astype(int)].tolist()
            return picks

        train_frames = np.random.default_rng(args.seed).permutation(frames_of(tr_eps, args.frames_per_ep)).tolist()
        if args.max_frames:
            train_frames = train_frames[: args.max_frames]
        eval_frames = frames_of(ev_eps, args.eval_frames)
        meta = dict(train_episodes=len(tr_eps), eval_episodes=ev_eps, train_frames=len(train_frames),
                    eval_frames=len(eval_frames), suites=table.set_index("episode_index").loc[tr_eps, "suite"]
                    .value_counts().to_dict(), args=vars(args), model={k: str(v) for k, v in m.items()},
                    gpu=torch.cuda.get_device_name(0))
        (out / f"meta_gpu{args.gpu}.json").write_text(json.dumps(meta, indent=1, default=str))
        log(f"train frames {len(train_frames)} from {len(tr_eps)} episodes, eval frames {len(eval_frames)}")

        def loader(idx: list[int]) -> Any:
            return DataLoader(Subset(ds, idx), batch_size=args.batch, num_workers=8)

        claims = out / "claims"
        claims.mkdir(exist_ok=True)
        for fam, layers in parse_groups(args.groups):
            names = [f"{fam}{L:02d}" for L in layers]
            if all((out / n / "tc.pt").exists() for n in names):
                log(f"group {names}: done, skip")
                continue
            # shared work queue between GPU processes: a group belongs to the first GPU that claims it
            cl = claims / f"{fam}_{'-'.join(map(str, layers))}"
            try:
                fd = os.open(cl, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(args.gpu).encode())
                os.close(fd)
            except FileExistsError:
                if cl.read_text().strip() != str(args.gpu):
                    log(f"group {names}: claimed by GPU {cl.read_text().strip()}, skip")
                    continue
            col = Collector(policy, fam, layers)
            col.pre = pre
            chunk = args.chunk_frames or (2000 if fam == "pg" else 1000)
            n_chunks = (len(train_frames) + chunk - 1) // chunk
            ev = col.run(loader(eval_frames))
            ev_var = {L: ev[L]["y"].float().var(0).sum() for L in layers}
            d_model = ev[layers[0]]["x"].shape[1]
            tcs: dict[int, Any] = {}
            opts: dict[int, Any] = {}
            start = 0
            for L, n in zip(layers, names, strict=True):
                cfg = TCConfig(d_model, d_model, args.expansion * d_model, args.k, film=(fam == "ae"))
                tcs[L] = Transcoder(cfg, seed=args.seed).cuda()
                opts[L] = torch.optim.Adam(tcs[L].parameters(), lr=args.lr)
                ck = out / n / "ckpt.pt"
                if ck.exists():
                    s = torch.load(ck, map_location="cuda")
                    tcs[L].load_state_dict(s["tc"])
                    opts[L].load_state_dict(s["opt"])
                    start = s["chunks_done"]
            log(f"group {names}: {n_chunks} chunks of {chunk} frames, resume at chunk {start}")
            steps_done = {L: 0 for L in layers}
            for c in range(start, n_chunks):
                t0 = time.time()
                idx = train_frames[c * chunk : (c + 1) * chunk]
                data = col.run(loader(idx))
                t_col = time.time() - t0
                prog = c / n_chunks
                row: dict[str, Any] = dict(chunk=c, frames=len(idx), sec_collect=t_col)
                for L, n in zip(layers, names, strict=True):
                    tc, opt, d = tcs[L], opts[L], data[L]
                    if c == 0:
                        sub = torch.randperm(d["x"].shape[0])[:200_000]
                        tc.init_stats(d["x"][sub].cuda(), d["y"][sub].cuda())
                    x, y = d["x"].pin_memory(), d["y"].pin_memory()
                    tt = d["t"] if "t" in d else None
                    perm = torch.randperm(x.shape[0])
                    nb = x.shape[0] // args.bs
                    acc = []
                    for b in range(nb):
                        frac = prog + (b / nb) / n_chunks
                        g_step = c * nb + b
                        lr = args.lr * min(1.0, (g_step + 1) / 300) * min(1.0, (1 - frac) / 0.3)
                        for pg_ in opt.param_groups:
                            pg_["lr"] = lr
                        ii = perm[b * args.bs : (b + 1) * args.bs]
                        loss, mm = tc.loss(x[ii].cuda(non_blocking=True), y[ii].cuda(non_blocking=True),
                                           None if tt is None else tt[ii].cuda(non_blocking=True))
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                        acc.append(mm["nmse"])
                    steps_done[L] += nb
                    row[f"{n}_train_nmse"] = float(np.mean(acc))
                    row[f"{n}_dead"] = mm["dead_frac"]
                    row["lr"] = lr
                    if (c + 1) % args.eval_every == 0 or c + 1 == n_chunks:
                        e = tc.evaluate(ev[L]["x"], ev[L]["y"], ev[L].get("t"))
                        row[f"{n}_eval_nmse"] = float(e["se"].mean() / ev_var[L])
                    if (c + 1) % args.ckpt_every == 0 and c + 1 < n_chunks:
                        (out / n).mkdir(parents=True, exist_ok=True)
                        tmp = out / n / "ckpt.pt.tmp"
                        torch.save({"tc": tc.state_dict(), "opt": opt.state_dict(), "chunks_done": c + 1}, tmp)
                        tmp.replace(out / n / "ckpt.pt")
                del data
                row["sec"] = time.time() - t0
                with open(out / f"log_{fam}_{'-'.join(map(str, layers))}.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")
                log(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}))
            for L, n in zip(layers, names, strict=True):
                tc = tcs[L]
                e = tc.evaluate(ev[L]["x"], ev[L]["y"], ev[L].get("t"))
                res: dict[str, Any] = dict(layer=n, eval_nmse=float(e["se"].mean() / ev_var[L]),
                                           l0=float(e["l0"].float().mean()), dead_frac=float(
                                               (tc.since_fired > tc.cfg.dead_tokens).float().mean()),
                                           n_train_frames=len(train_frames))
                if fam == "pg":
                    gg = ev[L]["g"].long()
                    res["eval_nmse_by_group"] = {GROUP_NAMES[g]: float(e["se"][gg == g].mean() / ev_var[L])
                                                 for g in gg.unique().tolist()}
                else:
                    tv = ev[L]["t"]
                    res["eval_nmse_by_t"] = {f"{v:.1f}": float(e["se"][tv == v].mean() / ev_var[L])
                                             for v in sorted(set(tv.tolist()))}
                tc.save(out / n, {"result": res})
                (out / n / "ckpt.pt").unlink(missing_ok=True)
                log(f"{n} final {json.dumps(res)}")
            del tcs, opts, ev
            torch.cuda.empty_cache()
    log("all groups done")


if __name__ == "__main__":
    main()
