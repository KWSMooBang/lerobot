"""T039: VLM (PaliGemma prefix) attention of every task-instruction token to every image patch, per layer × head.

Same 36 episodes as T038 (<T038 out>/episodes.csv: per Goal / Spatial / Object task the lowest-init success + all
failures). Prefix-only replay of the stored policy inputs, exactly as T035 vlm_attn_extract.py (same batch
construction and T028 sub-batching, eager attention, forward hooks on the 18 VLM decoder layers; no denoising, no
noise). Per call, per layer, per head, for each instruction token (query = the "task" segment, e.g. ▁put ▁the ▁bowl):

  i2p    (C, 18, 8, n_i, 512) f16  post-softmax attention instruction token → image patch
                                   (keys 0–255 agentview, 256–511 wrist; 16 × 16 row-major, upright frame order)
  mass   (C, 18, 8, n_i, 6)   f32  the token's attention summed per key type (agentview, wrist, BOS, instruction,
                                   state, template); rows sum to 1 (bf16 softmax: ≤ ~2e-3)
  p2i    (C, 18, 8, 512, n_i) f16  reverse direction: image patch (query) → instruction token (key)
  instr_pos / instr_ids / instr_tok  prefix position, token id and decoded string of each instruction token

Checks (per episode, in the log and the meta): VLM layer outputs reduced like T028 (segment mean → f16) vs T028
`vlm_seg`; head mean of i2p / p2i vs T035 `i2p` / `p2i` (stored files) and vs T035 ③ `full` rows; attention on
masked keys (language padding + the empty third camera, segment PAD) exactly 0.

Subcommands:
  extract   GPU. <cache>/<suite>/<task>/i<NN>_<outcome>.npz, log <cache>/extract.jsonl (resumable)
  check     T035 agreement (i2p, p2i, ③) → <out>/checks.json
(figures: vlm_instr_patch_figs.py)

  CUDA_VISIBLE_DEVICES=1 python vlm_instr_patch.py extract [--only goal/G2] [--cache <smoke dir>]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "serve"), str(HERE.parent / "parallel")]

from rich_extract import _index_batch, _pearson, load_model, prompt_layout, save_npz  # noqa: E402
from serve.activations import IMG_TOKENS, PAD, PREFIX_SEGMENTS  # noqa: E402
from vlm_attn_extract import F16_MAX, N_IMG_PATCH, N_SEG, TASK_SEG, VlmAttnHooks, tok_strings  # noqa: E402

from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS  # noqa: E402

T038_OUT = Path("/outputs/VLA-shortcut-exps/experiments/libero_attn_layer_head")
OUT = Path("/outputs/VLA-shortcut-exps/experiments/libero_vlm_instr_patch")
CACHE = Path("/data0/woosung/datasets/VLA-shortcut-exps/cache/t039_vlm_instr_patch")
RICH = Path("/outputs/VLA-shortcut-exps/rich_acts")
T035 = Path("/data0/woosung/datasets/VLA-shortcut-exps/vlm_attn")


def read_episodes(out: Path) -> list[dict[str, str]]:
    with open(out / "episodes.csv", newline="") as f:
        return list(csv.DictReader(f))


def reduce_instr(w: torch.Tensor, seg: torch.Tensor, instr_pos: torch.Tensor) -> dict[str, torch.Tensor]:
    """One layer's weights (B, H, P, P) → per-head instruction-token rows / columns and key-type mass."""
    wf = w.float()
    B, H, P, _ = wf.shape  # noqa: N806
    wq = wf[:, :, instr_pos, :]  # (B, H, n_i, P)
    S = torch.nn.functional.one_hot(seg[:, :P].clamp(max=PAD), PAD + 1).float()  # (B, P, 8)  # noqa: N806
    mass = torch.einsum("bhqk,bks->bhqs", wq, S)  # (B, H, n_i, 8)
    return {
        "i2p": wq[..., :N_IMG_PATCH],
        "p2i": wf[:, :, :N_IMG_PATCH][..., instr_pos],
        "mass": mass[..., :N_SEG],
        "masked": mass[..., N_SEG:].sum(-1),  # (B, H, n_i): action (absent in the prefix) + PAD keys
        "cam3": wq[..., N_IMG_PATCH : N_IMG_PATCH + IMG_TOKENS].sum(-1),  # third camera keys (empty → masked)
    }


class InstrHooks(VlmAttnHooks):
    """T035 hooks (same layer-output → vlm_seg check), attention reduced to the instruction tokens per head."""

    def start(self, seg: torch.Tensor, instr_pos: torch.Tensor) -> None:  # type: ignore[override]
        super().start(seg, instr_pos, None, None)

    def _attn(self, i: int) -> Any:
        def hook(_mod: Any, _inp: Any, out: Any) -> None:
            if not self.active:
                return
            w = out[1] if isinstance(out, tuple) and len(out) > 1 else None
            if w is None:
                raise RuntimeError("VLM attention returned no weights (not eager)")
            self.res[i] = reduce_instr(w, self.seg, self.instr_pos)

        return hook


def run_episode(r: dict[str, str], L: Any, hooks: InstrHooks, tok: Any, dev: str, max_batch: int) -> tuple[dict, dict]:  # noqa: N803
    from serve.engine import LIBERO_IMAGE_MAP, Engine
    from vlm_attn_extract import prefix_forward

    with np.load(r["obs_path"]) as z:
        d = {k: z[k] for k in z.files}
    C = len(d["t"])  # noqa: N806
    instruction = str(d["instruction"])
    obs = [{"image": d["image"][k], "image2": d["image2"][k], "state": d["state"][k]} for k in range(C)]
    batch = L.pre(Engine.wire_batch(SimpleNamespace(image_map=LIBERO_IMAGE_MAP), obs, [instruction] * C))
    policy = L.policy
    cfg = policy.config
    tokens = batch[OBS_LANGUAGE_TOKENS]
    masks = batch[OBS_LANGUAGE_ATTENTION_MASK].bool()
    n_img = len(cfg.image_features)
    seg, ntok, lang_pos, lang_valid, lang_ids, lang_seg = prompt_layout(tok, tokens, masks, n_img, cfg.chunk_size)
    P = n_img * IMG_TOKENS + tokens.shape[1]  # noqa: N806
    seg = seg[:, :P]
    ipos = [tuple(lang_pos[c][torch.from_numpy(lang_seg[c] == TASK_SEG)].tolist()) for c in range(C)]
    if len(set(ipos)) != 1:
        raise RuntimeError(f"instruction token positions differ between calls: {set(ipos)}")
    instr_pos = torch.tensor(ipos[0], dtype=torch.long)
    instr_ids = lang_ids[0][lang_seg[0] == TASK_SEG].tolist()
    seg_d, instr_d = seg.to(dev), instr_pos.to(dev)
    parts: dict[str, list[torch.Tensor]] = {}
    vseg = []
    n_sub = -(-C // max_batch)
    size = -(-C // n_sub)  # T028 sub-batching: same batch shapes, same numerics
    t0 = time.time()
    for lo in range(0, C, size):
        idx = list(range(lo, min(C, lo + size)))
        sub = _index_batch(batch, idx, C) if len(idx) < C else batch
        hooks.start(seg_d[idx], instr_d)
        try:
            with torch.inference_mode():
                prefix_forward(policy, sub)
        except BaseException:
            hooks.active = False
            raise
        res, vs = hooks.stop()
        for k, v in res.items():
            parts.setdefault(k, []).append((v.half() if k in ("i2p", "p2i") else v).cpu())
        vseg.append(vs.cpu())
    torch.cuda.synchronize()
    sec = time.time() - t0
    o = {k: torch.cat(v).numpy() for k, v in parts.items()}
    vlm_seg = torch.cat(vseg).numpy()
    vlm_seg16 = vlm_seg.astype(np.float16) if np.abs(vlm_seg).max() <= F16_MAX else vlm_seg
    with np.load(r["rich_path"]) as z:
        old = z["vlm_seg"]
    info: dict[str, Any] = {
        "calls": C, "n_instr": len(instr_ids), "P": P, "sec_gpu": round(sec, 2),
        "masked_max": float(o["masked"].max()), "cam3_max": float(o["cam3"].max()),
        "mass_row_err_max": float(np.abs(o["mass"].sum(-1) - 1).max()),
        "vlm_seg_bit_equal": bool(old.dtype == vlm_seg16.dtype and np.array_equal(old, vlm_seg16)),
        "vlm_seg_r": _pearson(old.astype(np.float32), vlm_seg),
        "vlm_seg_max_diff": float(np.abs(old.astype(np.float32) - vlm_seg16.astype(np.float32)).max()),
    }  # fmt: skip
    meta = {
        "dir": r["dir"], "episode": r["episode"], "job": r["job"], "instruction": instruction,
        "segments": PREFIX_SEGMENTS, "n_layers": int(o["i2p"].shape[1]), "n_heads": int(o["i2p"].shape[2]),
        "attention": "eager, post-softmax, prefix-only pass (T035 replay)",
        "patch_order": "keys 0-255 agentview (observation.images.image), 256-511 wrist (image2); 16x16 row-major",
        "replay_machine": "VGI-102 GPU 1 (RTX 4090)", "info": info,
    }  # fmt: skip
    ep = {
        "i2p": o["i2p"], "p2i": o["p2i"], "mass": o["mass"].astype(np.float32),
        "instr_pos": instr_pos.numpy().astype(np.int16), "instr_ids": np.asarray(instr_ids, np.int32),
        "instr_tok": np.asarray(tok_strings(tok, instr_ids)), "seg_ntok": ntok[:, :N_SEG], "t": d["t"],
        "meta": np.asarray(json.dumps(meta)),
    }  # fmt: skip
    return ep, info


def cmd_extract(a: argparse.Namespace) -> None:
    out, cache = Path(a.out), Path(a.cache)
    rows = read_episodes(out)
    if a.only:
        rows = [r for r in rows if any(s in r["dir"] for s in a.only.split(","))]
    todo = [r for r in rows if not (cache / f"{r['dir']}.npz").exists()]
    tic = time.time()
    L, tok = load_model("cuda")  # noqa: N806
    hooks = InstrHooks(L.policy)
    print(f"[t039] {len(todo)}/{len(rows)} to do; load {time.time() - tic:.0f}s", flush=True)
    cache.mkdir(parents=True, exist_ok=True)
    with open(cache / "extract.jsonl", "a") as log:
        for i, r in enumerate(todo, 1):
            t0 = time.time()
            ep, info = run_episode(r, L, hooks, tok, "cuda", a.max_batch)
            p = cache / f"{r['dir']}.npz"
            save_npz(p, ep)
            mb = p.stat().st_size / 2**20
            line = {"dir": r["dir"], **info, "sec_total": round(time.time() - t0, 2), "mb": round(mb, 1),
                    "time": time.strftime("%Y-%m-%dT%H:%M:%S")}  # fmt: skip
            log.write(json.dumps(line) + "\n")
            log.flush()
            print(f"[t039] {i}/{len(todo)} {r['dir']} C={info['calls']} n_i={info['n_instr']} {line['sec_total']}s "
                  f"{mb:.0f}MB vlm_seg bit={info['vlm_seg_bit_equal']} r={info['vlm_seg_r']:.8f} "
                  f"masked={info['masked_max']:.1e} cam3={info['cam3_max']:.1e} row={info['mass_row_err_max']:.1e}",
                  flush=True)  # fmt: skip
            if i == 1:
                print(f"[t039] peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    print(f"[t039] wall {time.time() - tic:.0f}s", flush=True)


def t035_rel(r: dict[str, str]) -> str:
    return str(Path(r["rich_path"]).relative_to(RICH))


def cmd_check(a: argparse.Namespace) -> None:
    out, cache = Path(a.out), Path(a.cache)
    rows = read_episodes(out)
    logs = {}
    for line in (cache / "extract.jsonl").read_text().splitlines():
        x = json.loads(line)
        logs[x["dir"]] = x  # last line per episode wins (re-runs)
    per = []
    for r in rows:
        z = np.load(cache / f"{r['dir']}.npz")
        i2p_m = z["i2p"].astype(np.float32).mean(2)  # (C, 18, n_i, 512)
        p2i_m = z["p2i"].astype(np.float32).mean(2)
        e = np.load(T035 / "ep" / t035_rel(r))
        res: dict[str, Any] = {"dir": r["dir"]}
        res["instr_tok_same_t035"] = bool(np.array_equal(e["instr_tok"], z["instr_tok"]))
        for k, mine in (("i2p", i2p_m), ("p2i", p2i_m)):
            ref = e[k].astype(np.float32)
            res[f"{k}_maxdiff_t035"] = float(np.abs(ref - mine).max())
            res[f"{k}_r_t035"] = _pearson(ref, mine)
        fp = T035 / "full" / t035_rel(r)
        if fp.exists():
            f = np.load(fp)
            pos = f["full_pos"]  # (C, V) prefix position per valid token
            full = f["full"]
            ip = z["instr_pos"].astype(int)
            rows_idx = np.stack([[int(np.nonzero(pos[c] == p)[0][0]) for p in ip] for c in range(len(pos))])
            ref = np.stack([full[c][:, rows_idx[c], :N_IMG_PATCH] for c in range(len(pos))]).astype(np.float32)
            res["i2p_maxdiff_full"] = float(np.abs(ref - i2p_m).max())
            res["i2p_r_full"] = _pearson(ref, i2p_m)
        lg = logs[r["dir"]]
        res.update({k: lg[k] for k in ("vlm_seg_bit_equal", "vlm_seg_r", "vlm_seg_max_diff", "masked_max",
                                       "cam3_max", "mass_row_err_max", "sec_total", "sec_gpu", "mb", "calls")})  # fmt: skip
        per.append(res)
    num = [k for k in per[0] if k != "dir" and not isinstance(per[0][k], bool)]
    summ = {k: {"min": float(np.min([p[k] for p in per])), "median": float(np.median([p[k] for p in per])),
                "max": float(np.max([p[k] for p in per]))} for k in num}  # fmt: skip
    s = {
        "episodes": len(per), "calls": int(sum(p["calls"] for p in per)),
        "vlm_seg_bit_equal": f"{sum(p['vlm_seg_bit_equal'] for p in per)}/{len(per)}",
        "instr_tok_same_t035": f"{sum(p['instr_tok_same_t035'] for p in per)}/{len(per)}",
        "gpu_h_episodes": round(sum(p["sec_total"] for p in per) / 3600, 4),
        "cache_gb": round(sum(f.stat().st_size for f in cache.rglob("*.npz")) / 2**30, 3),
        "summary": summ, "per_episode": per,
    }  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    (out / "checks.json").write_text(json.dumps(s, indent=1))
    print(json.dumps({k: v for k, v in s.items() if k != "per_episode"}, indent=1))


def main() -> None:
    torch.set_num_threads(min(8, torch.get_num_threads()))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("extract", "check"):
        p = sp.add_parser(name)
        p.add_argument("--out", default=str(OUT))
        p.add_argument("--cache", default=str(CACHE))
        if name == "extract":
            p.add_argument("--only", default=None, help="comma list of substrings of the episode dir")
            p.add_argument("--max-batch", type=int, default=32)
    a = ap.parse_args()
    {"extract": cmd_extract, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    main()
