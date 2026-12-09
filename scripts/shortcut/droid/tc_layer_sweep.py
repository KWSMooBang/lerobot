"""T065: which VLM transcoders break the open-loop action? Replace one layer (single) or layers 0..L (cum).

    HF_HUB_OFFLINE=1 PYTHONPATH=src python scripts/shortcut/droid/tc_layer_sweep.py --gpu 5 --out <dir> \
        --tc-root <t063 run1> --ref <t064>/openloop_none [--sweep single,cum] [--n-frames 500 --seeds 2]
        [--extra 'name|pg08=<tc dir>[,pg09=<dir>]|black']   (repeatable; |black = keep the real MLP output on
                                                            letterbox-black image tokens)

Frames, prompts, camera and noise are the first `n-frames` frames of the reference open-loop run (openloop.py,
exterior camera 1, noise_for(1000·k + s)), so run "none" reproduces its predictions. The policy is loaded once;
one forward hook per VLM MLP returns TC(x̃) (no error term) when its layer is active in the current run.
Metrics (openpi normalized space, joints 0–6, against the reference predictions of the same frame and seed):
d = mean squared difference, ratio = d / the reference's own noise spread (median over frames), cos over the
chunk, error vs GT, gripper decision agreement.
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
N_VLM = 17


def parse_extra(s: str) -> tuple[str, dict[int, str], bool]:
    parts = s.split("|")
    layers = {}
    for kv in parts[1].split(","):
        k, v = kv.split("=")
        assert k.startswith("pg"), k
        layers[int(k[2:])] = v
    return parts[0], layers, len(parts) > 2 and parts[2] == "black"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tc-root", required=True)
    ap.add_argument("--ref", required=True, help="openloop.py output dir without replacement")
    ap.add_argument("--sweep", default="single,cum", help="comma list of single,cum or empty")
    ap.add_argument("--extra", action="append", default=[])
    ap.add_argument("--n-frames", type=int, default=500)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import torch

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

    ref = np.load(Path(args.ref) / "preds.npz")
    F, S = min(args.n_frames, len(ref["episode"])), args.seeds
    eps, ts, prompts = ref["episode"][:F], ref["t"][:F], ref["prompt"][:F]
    ref_pred = ref["preds"][:F, :S]
    gts = ref["gts"][:F]
    ds = LeRobotDataset(dc.DROID_REPO, root=dc.DROID_ROOT, episodes=sorted({int(e) for e in eps}))
    ep_col, fr_col = np.asarray(ds.hf_dataset["episode_index"]), np.asarray(ds.hf_dataset["frame_index"])
    pos = {(int(e), int(f)): i for i, (e, f) in enumerate(zip(ep_col, fr_col, strict=True))}
    batches = []
    for i0 in range(0, F, args.batch):
        items = []
        for k in range(i0, min(F, i0 + args.batch)):
            it = ds[pos[(int(eps[k]), int(ts[k]))]]
            items.append(dc.policy_input(dc.to_uint8_hwc(it[dc.DS_CAMS["ext1"]]),
                                         dc.to_uint8_hwc(it[dc.DS_CAMS["wrist"]]),
                                         it["observation.state"].numpy().astype(np.float32), str(prompts[k])))
        batches.append((i0, dc.collate(items)))
    log(f"{F} frames cached, {time.time() - t0:.0f}s")

    policy, pre, post, meta = dc.load_policy_droid(device=dev, dtype="bf16")
    model = policy.model
    layers = model.paligemma_with_expert.paligemma.model.language_model.layers
    st: dict[str, Any] = {"active": {}, "keep_black": False}
    tc_cache: dict[str, Any] = {}

    def get_tc(path: str) -> Any:
        if path not in tc_cache:
            tc_cache[path] = Transcoder.load(Path(path), dev).eval()
        return tc_cache[path]

    orig_embed = model.embed_prefix

    def embed_wrapped(images: Any, img_masks: Any, tokens: Any, masks: Any, *a: Any, **kw: Any) -> Any:
        o = orig_embed(images, img_masks, tokens, masks, *a, **kw)
        b, lp = o[1].shape
        black = torch.zeros(b, lp, dtype=torch.bool, device=o[1].device)
        for slot in (0, 1):
            im = images[slot]
            black[:, slot * 256 : (slot + 1) * 256] = (im <= -1.0 + 1e-3).reshape(b, 3, 16, 14, 16, 14).all(5).all(
                3).all(1).reshape(b, 256)
        st["black"] = black
        return o

    def mk(L: int) -> Any:
        def hook(_m: Any, inp: tuple, outp: Any) -> Any:
            tc = st["active"].get(L)
            if tc is None:
                return None
            x = inp[0]
            b, n, d = x.shape
            y = tc(x.reshape(-1, d).float()).reshape(b, n, -1)
            if st["keep_black"]:
                y = torch.where(st["black"][..., None], outp.float(), y)
            return y.to(outp.dtype)

        return hook

    model.embed_prefix = embed_wrapped
    for L in range(N_VLM):
        layers[L].mlp.register_forward_hook(mk(L))

    pn_ref = dc.openpi_normalize(ref_pred.astype(np.float64), "actions")[..., :7]
    spread = ((pn_ref[:, 0] - pn_ref[:, 1]) ** 2).mean(axis=(-1, -2)) if S > 1 else ref["spread"][:F]
    gn = dc.openpi_normalize(gts.astype(np.float64), "actions")[..., :7]

    done = set()
    if (out / "runs.jsonl").exists():  # resume
        done = {json.loads(line)["name"] for line in (out / "runs.jsonl").read_text().splitlines() if line}

    def run(name: str, active: dict[int, str], keep_black: bool = False) -> dict[str, Any] | None:
        if name in done:
            return None
        t1 = time.time()
        for p in [p for p in tc_cache if p not in active.values()]:  # 24 GB: keep only this run's transcoders
            del tc_cache[p]
        torch.cuda.empty_cache()
        st["active"] = {L: get_tc(p) for L, p in active.items()}
        st["keep_black"] = keep_black
        preds = np.zeros((F, S, dc.CHUNK, dc.DIM), np.float32)
        for i0, batch in batches:
            nb = len(batch["task"])
            for s in range(S):
                noise = torch.from_numpy(np.concatenate([dc.noise_for(1000 * (i0 + j) + s) for j in range(nb)]))
                preds[i0 : i0 + nb, s] = dc.predict(policy, pre, post, dict(batch), noise=noise.to(dev))
        pn = dc.openpi_normalize(preds.astype(np.float64), "actions")[..., :7]
        d = ((pn - pn_ref) ** 2).mean(axis=(-1, -2))
        a, o = pn.reshape(F * S, -1), pn_ref.reshape(F * S, -1)
        cos = (a * o).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(o, axis=1) + 1e-9)
        err = ((pn - gn[:, None]) ** 2).mean(axis=(-1, -2))
        ratio = d.mean(1) / np.maximum(spread, 1e-12)
        g, g0 = preds[..., 7] > dc.GRIPPER_THRESHOLD, ref_pred[..., 7] > dc.GRIPPER_THRESHOLD
        r = {"name": name, "layers": sorted(active), "keep_black": keep_black, "d_mean": float(d.mean()),
             "ratio_median": float(np.median(ratio)), "frac_ratio_gt3": float((ratio > 3).mean()),
             "cos_mean": float(cos.mean()), "cos_median": float(np.median(cos)), "err_mean": float(err.mean()),
             "grip_agree": float((g == g0).mean()), "sec": time.time() - t1}
        log(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}))
        with open(out / "runs.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")
        return r

    root = Path(args.tc_root)
    path = lambda L: str(root / f"pg{L:02d}")  # noqa: E731
    run("none", {})
    modes = [m for m in args.sweep.split(",") if m]
    if "single" in modes:
        for L in range(N_VLM):
            run(f"single_pg{L:02d}", {L: path(L)})
    if "cum" in modes:
        for L in range(1, N_VLM):
            run(f"cum_pg00-{L:02d}", {j: path(j) for j in range(L + 1)})
    for spec in args.extra:
        name, act, kb = parse_extra(spec)
        run(name, act, kb)
    (out / "meta.json").write_text(json.dumps({"args": vars(args), "meta": meta, "frames": F, "seeds": S,
                                               "spread_mean": float(spread.mean()), "wall_s": time.time() - t0},
                                              indent=1, default=str))
    log("done")


if __name__ == "__main__":
    main()
