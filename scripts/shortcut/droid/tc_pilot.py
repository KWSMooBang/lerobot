"""T066: which training change fixes the VLM transcoders? Several variants of one layer trained on the same stream.

    HF_HUB_OFFLINE=1 PYTHONPATH=src python scripts/shortcut/droid/tc_pilot.py --gpu 5 --layer 8 --out <dir>
        [--train-range 0-9999 --max-frames 80000 --passes 2]

One activation stream (pi05_droid bf16, DROID frames as T063: non-idle, every 15th, random exterior camera and
instruction) is collected chunk by chunk for VLM layer `--layer`; every variant trains on the same chunk:

  base   16×, k 64, one pass over each chunk (= T063)
  A      + `passes` passes over each chunk (more optimizer steps per collected token)
  AB     + skip term W_skip·x̃ (transcoder.TCConfig.skip)
  ABC    + letterbox-black image tokens left out of training (they carry no information; at analysis time the
           real MLP output is kept there and counted as error)
  ABCE   + 32× dictionary

Evaluation (held-out 90000–90999, the same 100 episodes / 1,430 frames as T063): nMSE over all tokens and over
non-black tokens (denominator: Σ_j Var(y_j) over all eval tokens, as T063), and per region. Each variant is saved
as <out>/<variant>/ (Transcoder.save) for tc_layer_sweep.py --extra.
GPU (24 GB) is time-shared: the transcoders + Adam states go to CPU while the policy collects, the policy goes to
CPU while the transcoders train.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import droid_common as dc  # noqa: E402

sys.path.insert(0, str(dc.SHORTCUT / "circuit"))
REGIONS = ["ext_content", "ext_black", "wrist_content", "wrist_black", "text"]
VARIANTS = {  # name: (expansion, skip, multi-pass, exclude black)
    "base": (16, False, False, False),
    "A": (16, False, True, False),
    "AB": (16, True, True, False),
    "ABC": (16, True, True, True),
    "ABCE": (32, True, True, True),
}


class Stop(Exception):  # noqa: N818
    pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--layer", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-range", default="0-9999")
    ap.add_argument("--eval-range", default="90000-90999")
    ap.add_argument("--eval-eps", type=int, default=100)
    ap.add_argument("--max-frames", type=int, default=80000)
    ap.add_argument("--stride", type=int, default=15)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import torch
    from torch.utils.data import ConcatDataset, DataLoader, Subset

    import tc_data
    from transcoder import TCConfig, Transcoder

    sys.path.insert(0, str(dc.SHORTCUT / "train"))
    from sc_train import acquire_gpu_locks, gpu_inventory

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    t0 = time.time()
    rng_ = lambda s: tuple(int(x) for x in s.split("-"))  # noqa: E731
    picks_f = out / "picks.json"
    if picks_f.exists():
        pk = json.loads(picks_f.read_text())
        tr, ev = [tuple(p) for p in pk["train"]], [tuple(p) for p in pk["eval"]]
    else:
        table, info = tc_data.frame_table(ep_range=rng_(args.train_range))
        tr = tc_data.pick_frames(table, info, rng_(args.train_range), 0, args.seed, 0, 0.5, args.stride)
        table, info = tc_data.frame_table(ep_range=rng_(args.eval_range))
        ev = tc_data.pick_frames(table, info, rng_(args.eval_range), 0, args.seed + 1, args.eval_eps, 0.5,
                                 args.stride)
        perm = np.random.default_rng(args.seed).permutation(len(tr))
        tr = [tr[i] for i in perm][: args.max_frames]
        picks_f.write_text(json.dumps({"train": tr, "eval": ev}))
    log(f"train {len(tr)} frames ({len({p[0] for p in tr})} episodes), eval {len(ev)}, {time.time() - t0:.0f}s")

    stack = ExitStack()
    acquire_gpu_locks(stack, [args.gpu], gpu_inventory())
    dev = f"cuda:{args.gpu}"
    torch.cuda.set_device(args.gpu)
    log("GPU lock acquired")
    eps = sorted({p[0] for p in tr} | {p[0] for p in ev})
    ds = LeRobotDataset(dc.DROID_REPO, root=dc.DROID_ROOT, episodes=eps)
    both = ConcatDataset([tc_data.DroidFrames(ds, tr), tc_data.DroidFrames(ds, ev)])
    policy, pre, _post, meta = dc.load_policy_droid(device=dev, dtype="bf16")
    model = policy.model
    mlp = model.paligemma_with_expert.paligemma.model.language_model.layers[args.layer].mlp

    def loader(idx: list[int]) -> Any:
        return DataLoader(Subset(both, idx), batch_size=args.batch, num_workers=8, collate_fn=dc.collate)

    tcs: dict[str, Any] = {}
    opts: dict[str, Any] = {}

    def park(where: str) -> None:
        for n in tcs:
            tcs[n].to(where)
            for stt in opts[n].state.values():
                for k_, v_ in stt.items():
                    if torch.is_tensor(v_) and v_.dim() > 0:
                        stt[k_] = v_.to(where)
        torch.cuda.empty_cache()

    def collect(idx: list[int]) -> dict[str, Any]:
        """x, y (bf16, CPU) and region id (int8) of every valid prefix token of the layer."""
        park("cpu")
        model.to(dev)
        buf: dict[str, list] = {"x": [], "y": [], "r": []}
        st: dict[str, Any] = {}
        orig = model.embed_prefix

        def embed_wrapped(images: Any, img_masks: Any, tokens: Any, masks: Any, *a: Any, **kw: Any) -> Any:
            o = orig(images, img_masks, tokens, masks, *a, **kw)
            pad = o[1]
            b, lp = pad.shape
            reg = torch.full((b, lp), -1, dtype=torch.long, device=pad.device)
            for slot, (rc, rb) in enumerate(((0, 1), (2, 3))):
                black = (images[slot] <= -1.0 + 1e-3).reshape(b, 3, 16, 14, 16, 14).all(5).all(3).all(1)
                reg[:, slot * 256 : (slot + 1) * 256] = torch.where(black.reshape(b, 256), rb, rc)
            reg[:, 768:] = 4
            reg[~pad] = -1
            st["reg"] = reg
            return o

        def hook(_m: Any, inp: tuple, outp: Any) -> None:
            r = st["reg"]
            keep = r >= 0
            buf["x"].append(inp[0][keep].to(torch.bfloat16).cpu())
            buf["y"].append(outp[keep].to(torch.bfloat16).cpu())
            buf["r"].append(r[keep].to(torch.int8).cpu())
            raise Stop

        model.embed_prefix = embed_wrapped
        h = mlp.register_forward_hook(hook)
        try:
            for batch in loader(idx):
                with torch.inference_mode():
                    try:
                        policy.predict_action_chunk(pre(batch))
                    except Stop:
                        pass
        finally:
            h.remove()
            model.embed_prefix = orig
        model.to("cpu")
        torch.cuda.empty_cache()
        park(dev)
        return {k: torch.cat(v) for k, v in buf.items()}

    n_tr = len(tr)
    ev_data = collect(list(range(n_tr, n_tr + len(ev))))
    ev_var = float(ev_data["y"].float().var(0).sum())
    names = args.variants.split(",")
    d_model = ev_data["x"].shape[1]
    steps = {}
    for n in names:
        exp, skip, _mp, _xb = VARIANTS[n]
        tcs[n] = Transcoder(TCConfig(d_model, d_model, exp * d_model, args.k, skip=skip), seed=args.seed).to(dev)
        opts[n] = torch.optim.Adam(tcs[n].parameters(), lr=args.lr)
        steps[n] = 0

    def evaluate(n: str) -> dict[str, Any]:
        tc = tcs[n]
        e = tc.evaluate(ev_data["x"], ev_data["y"])
        se, r = e["se"].double(), ev_data["r"].long()
        nonblack = (r != 1) & (r != 3)
        res = {"nmse_all": float(se.mean() / ev_var), "nmse_nonblack": float(se[nonblack].mean() / ev_var),
               "by_region": {REGIONS[g]: float(se[r == g].mean() / ev_var) for g in range(5)},
               "dead_frac": float((tc.since_fired > tc.cfg.dead_tokens).float().mean())}
        if tc.cfg.skip:  # how much the linear skip alone explains
            with torch.no_grad():
                ys = []
                for i in range(0, ev_data["x"].shape[0], 8192):
                    xb, yb = ev_data["x"][i : i + 8192].to(dev), ev_data["y"][i : i + 8192].to(dev).float()
                    ys.append((yb - tc.b_dec - tc.skip_out(xb)).pow(2).sum(-1).cpu())
                res["nmse_skip_only"] = float(torch.cat(ys).double().mean() / ev_var)
        return res

    n_chunks = (n_tr + args.chunk - 1) // args.chunk
    log(f"layer pg{args.layer:02d}, variants {names}, {n_chunks} chunks, eval tokens {len(ev_data['r'])}")
    for c in range(n_chunks):
        t1 = time.time()
        data = collect(list(range(c * args.chunk, min(n_tr, (c + 1) * args.chunk))))
        row: dict[str, Any] = {"chunk": c, "sec_collect": time.time() - t1}
        r_all = data["r"].long()
        for n in names:
            t2 = time.time()
            exp, skip, mp, xb = VARIANTS[n]
            tc, opt = tcs[n], opts[n]
            sel = torch.nonzero((r_all != 1) & (r_all != 3)).squeeze(1) if xb else torch.arange(len(r_all))
            x, y = data["x"][sel].pin_memory(), data["y"][sel].pin_memory()
            if c == 0:
                sub = torch.randperm(x.shape[0])[:200_000]
                tc.init_stats(x[sub].to(dev), y[sub].to(dev))
            P = args.passes if mp else 1
            nb = x.shape[0] // args.bs
            acc = []
            for p in range(P):
                perm = torch.randperm(x.shape[0])
                for b in range(nb):
                    frac = (c + (p * nb + b) / (P * nb)) / n_chunks
                    lr = args.lr * min(1.0, (steps[n] + 1) / 300) * min(1.0, (1 - frac) / 0.3)
                    for g in opt.param_groups:
                        g["lr"] = lr
                    ii = perm[b * args.bs : (b + 1) * args.bs]
                    loss, mm = tc.loss(x[ii].to(dev, non_blocking=True), y[ii].to(dev, non_blocking=True))
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    steps[n] += 1
                    acc.append(mm["nmse"])
            row[f"{n}_train"] = float(np.mean(acc[-nb:]))
            row[f"{n}_sec"] = time.time() - t2
            if (c + 1) % args.eval_every == 0 or c + 1 == n_chunks:
                row[f"{n}_eval"] = evaluate(n)
        del data
        row["sec"] = time.time() - t1
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        short = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if not k.endswith("_eval")}
        log(json.dumps(short))
        for n in names:
            if f"{n}_eval" in row:
                e = row[f"{n}_eval"]
                log(f"  {n}: all {e['nmse_all']:.4f} nonblack {e['nmse_nonblack']:.4f} "
                    f"{ {k: round(v, 3) for k, v in e['by_region'].items()} }")
    final = {}
    for n in names:
        final[n] = evaluate(n)
        final[n]["steps"] = steps[n]
        tcs[n].save(out / n, {"result": {"layer": f"pg{args.layer:02d}", "variant": n, **final[n]}})
    (out / "summary.json").write_text(json.dumps({"layer": args.layer, "train_frames": n_tr, "eval_frames": len(ev),
                                                   "args": vars(args), "final": final, "meta": meta,
                                                   "wall_s": time.time() - t0}, indent=1, default=str))
    log("done " + json.dumps({n: round(v["nmse_all"], 4) for n, v in final.items()}))


if __name__ == "__main__":
    main()
