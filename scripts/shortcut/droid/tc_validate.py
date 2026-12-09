"""T064: per-layer reconstruction of the T063 DROID transcoders on the held-out episodes, split by token region.

    HF_HUB_OFFLINE=1 PYTHONPATH=src python scripts/shortcut/droid/tc_validate.py --gpu 5 \
        --tc-root <t063 run1> --out <dir> [--ep-range 90000-90999 --stride 15 --layers pg:0-16,ae:0-17]

Frames: tc_data.pick_frames over every successful instructed episode of --ep-range (non-idle frames, every
`stride`-th, random exterior camera 1/2, random instruction) — the same recipe as training, all held-out episodes.
The clean bf16 policy runs once per batch; forward hooks on the MLPs evaluate the transcoders on the real MLP
input and accumulate, per layer and region, Σ‖y − TC(x̃)‖², the token count and Σy, Σy² (per channel).

Regions
- VLM: ext (exterior camera, image slot 0) / wrist (slot 1), each split into content and black (letterbox
  padding: every pixel of the 14×14 patch is the pad value −1), and text (valid language tokens incl. <bos>).
- action expert: denoising step t = 1 − k/10 (FiLM input of the transcoder).

Reported per region R
- nmse:     mean_R ‖y − ŷ‖² / Σ_j Var_all(y_j)   (the training metric: denominator = variance over all tokens)
- fvu:      mean_R ‖y − ŷ‖² / Σ_j Var_R(y_j)     (fraction of the region's own variance left unexplained)
- share_se: share of the layer's total squared error that falls in R (what error nodes would carry)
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
VLM_REGIONS = ["ext_content", "ext_black", "wrist_content", "wrist_black", "text"]


def parse_layers(spec: str) -> list[tuple[str, int]]:
    out = []
    for part in spec.split(","):
        fam, r = part.split(":")
        a, _, b = r.partition("-")
        out += [(fam, L) for L in range(int(a), int(b or a) + 1)]
    return out


class Acc:
    """Per-region accumulators (float64 on GPU)."""

    def __init__(self, names: list[str], d: int, dev: Any):
        import torch

        z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=dev)  # noqa: E731
        self.names = names
        self.se, self.n, self.l0 = z(len(names)), z(len(names)), z(len(names))
        self.ys, self.yq = z(len(names), d), z(len(names), d)

    def add(self, r: Any, se: Any, l0: Any, y: Any) -> None:
        """r: (N,) region ids (−1 = skip), se/l0: (N,), y: (N, d)."""
        k = len(self.names)
        m = r >= 0
        r, se, l0, y = r[m], se[m].double(), l0[m].double(), y[m].double()
        self.se.index_add_(0, r, se)
        self.l0.index_add_(0, r, l0)
        self.n.index_add_(0, r, se.new_ones(se.shape))
        self.ys.index_add_(0, r, y)
        self.yq.index_add_(0, r, y * y)
        del k

    def result(self) -> dict[str, Any]:
        n = self.n.clamp_min(1)
        var_r = (self.yq / n[:, None] - (self.ys / n[:, None]) ** 2).sum(1)
        N = self.n.sum()
        var_all = (self.yq.sum(0) / N - (self.ys.sum(0) / N) ** 2).sum()
        out: dict[str, Any] = {"n_tokens": int(N), "nmse": float(self.se.sum() / N / var_all),
                               "l0": float(self.l0.sum() / N), "by_region": {}}
        for i, name in enumerate(self.names):
            if self.n[i] == 0:
                continue
            out["by_region"][name] = {
                "n": int(self.n[i]),
                "nmse": float(self.se[i] / n[i] / var_all),
                "fvu": float(self.se[i] / n[i] / var_r[i]),
                "share_se": float(self.se[i] / self.se.sum()),
                "share_tokens": float(self.n[i] / N),
                "y_norm2": float((self.yq[i].sum()) / n[i]),
            }
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--tc-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ep-range", default="90000-90999")
    ap.add_argument("--stride", type=int, default=15)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--layers", default="pg:0-16,ae:0-17")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--tok-chunk", type=int, default=4096)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import torch
    from torch.utils.data import DataLoader

    import tc_data
    from transcoder import Transcoder

    sys.path.insert(0, str(dc.SHORTCUT / "train"))
    from sc_train import acquire_gpu_locks, gpu_inventory

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    stack = ExitStack()
    acquire_gpu_locks(stack, [args.gpu], gpu_inventory())
    dev = f"cuda:{args.gpu}"
    torch.cuda.set_device(args.gpu)
    t0 = time.time()
    er = tuple(int(x) for x in args.ep_range.split("-"))
    table, info = tc_data.frame_table(ep_range=er)
    picks = tc_data.pick_frames(table, info, er, 0, args.seed, 0, 0.5, args.stride)
    if args.max_frames:
        picks = picks[: args.max_frames]
    eps = sorted({p[0] for p in picks})
    log(f"{len(picks)} frames from {len(eps)} episodes ({len({info[e]['building'] for e in eps})} buildings), "
        f"table {time.time() - t0:.0f}s")
    ds = LeRobotDataset(dc.DROID_REPO, root=dc.DROID_ROOT, episodes=eps)
    loader = DataLoader(tc_data.DroidFrames(ds, picks), batch_size=args.batch, num_workers=args.workers,
                        collate_fn=dc.collate)

    policy, pre, _post, meta = dc.load_policy_droid(device=dev, dtype="bf16")
    model = policy.model
    pwe = model.paligemma_with_expert
    mods = {"pg": pwe.paligemma.model.language_model.layers, "ae": pwe.gemma_expert.model.layers}
    n_steps = model.config.num_inference_steps
    layers = parse_layers(args.layers)
    tcs, accs = {}, {}
    for fam, L in layers:
        name = f"{fam}{L:02d}"
        tcs[name] = Transcoder.load(Path(args.tc_root) / name, dev).eval()
        d = tcs[name].cfg.d_out
        accs[name] = Acc(VLM_REGIONS if fam == "pg" else [f"{1 - k / n_steps:.1f}" for k in range(n_steps)], d, dev)
    log(f"policy + {len(tcs)} transcoders loaded, {torch.cuda.memory_allocated(dev) / 2**30:.1f} GiB")

    st: dict[str, Any] = {}
    orig_embed = model.embed_prefix

    def embed_wrapped(images: Any, img_masks: Any, tokens: Any, masks: Any, *a: Any, **kw: Any) -> Any:
        o = orig_embed(images, img_masks, tokens, masks, *a, **kw)
        pad = o[1]
        b, lp = pad.shape
        reg = torch.full((b, lp), -1, dtype=torch.long, device=pad.device)
        for slot, (rc, rb) in enumerate(((0, 1), (2, 3))):
            im = images[slot]  # (B, 3, 224, 224) in [−1, 1]
            black = (im <= -1.0 + 1e-3).reshape(b, 3, 16, 14, 16, 14).all(5).all(3).all(1).reshape(b, 256)
            reg[:, slot * 256 : (slot + 1) * 256] = torch.where(black, rb, rc)
        reg[:, 768:] = 4
        reg[~pad] = -1
        st.update(reg=reg, k={L: 0 for L in range(len(mods["ae"]))})
        st["black_frac"] = st.get("black_frac", []) + [
            [float((reg[:, :256] == 1).float().mean()), float((reg[:, 256:512] == 3).float().mean())]]
        return o

    def run_tc(name: str, x: Any, y: Any, t: Any) -> tuple[Any, Any]:
        tc = tcs[name]
        se, l0 = [], []
        for i in range(0, x.shape[0], args.tok_chunk):
            xb, yb = x[i : i + args.tok_chunk].float(), y[i : i + args.tok_chunk].float()
            tb = None if t is None else t[i : i + args.tok_chunk]
            vals, idx, _ = tc.encode(xb, tb)
            se.append((yb - tc.decode(vals, idx) - tc.skip_out(xb)).pow(2).sum(-1))
            l0.append((vals > 0).sum(-1))
        return torch.cat(se), torch.cat(l0)

    def mk(fam: str, L: int) -> Any:
        name = f"{fam}{L:02d}"

        def hook(_m: Any, inp: tuple, outp: Any) -> None:
            x, y = inp[0], outp
            b, n, d = x.shape
            x, y = x.reshape(-1, d), y.reshape(-1, y.shape[-1])
            if fam == "pg":
                r = st["reg"].reshape(-1)
                keep = r >= 0
                se, l0 = run_tc(name, x[keep], y[keep], None)
                accs[name].add(r[keep], se, l0, y[keep].float())
            else:
                k = st["k"][L]
                st["k"][L] += 1
                t = torch.full((x.shape[0],), 1.0 - k / n_steps, device=x.device)
                se, l0 = run_tc(name, x, y, t)
                accs[name].add(torch.full_like(se, k, dtype=torch.long), se, l0, y.float())

        return hook

    model.embed_prefix = embed_wrapped
    hs = [mods[fam][L].mlp.register_forward_hook(mk(fam, L)) for fam, L in layers]
    noise_seed = 0
    done = 0
    with torch.inference_mode():
        for batch in loader:
            nb = len(batch["task"])
            noise = torch.from_numpy(np.concatenate([dc.noise_for(noise_seed + j) for j in range(nb)])).to(dev)
            noise_seed += nb
            policy.predict_action_chunk(pre(batch), noise=noise)
            done += nb
            if done % (args.batch * 100) < nb:
                log(f"{done}/{len(picks)} frames {time.time() - t0:.0f}s")
    for h in hs:
        h.remove()
    model.embed_prefix = orig_embed

    res: dict[str, Any] = {}
    for name, acc in accs.items():
        r = acc.result()
        cfg_p = Path(args.tc_root) / name / "config.json"
        r["train_eval_nmse"] = json.loads(cfg_p.read_text())["result"]["eval_nmse"]
        res[name] = r
    bf = np.array(st["black_frac"])
    summary = {"frames": len(picks), "episodes": len(eps), "ep_range": args.ep_range, "stride": args.stride,
               "buildings": len({info[e]["building"] for e in eps}), "tc_root": args.tc_root, "meta": meta,
               "black_frac_tokens": {"ext": float(bf[:, 0].mean()), "wrist": float(bf[:, 1].mean())},
               "layers": res, "wall_s": time.time() - t0}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    for name, r in res.items():
        reg = {k: (round(v["nmse"], 3), round(v["fvu"], 3), round(v["share_se"], 2)) for k, v in r["by_region"].items()}
        log(f"{name} nmse {r['nmse']:.3f} (train-eval {r['train_eval_nmse']:.3f}) {reg}")


if __name__ == "__main__":
    main()
