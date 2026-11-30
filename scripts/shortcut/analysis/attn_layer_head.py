"""T038: action-expert attention per layer (18) × head (8), no head averaging, no layer grouping.

Replays the stored policy inputs (T021 attn_obs npz) of 36 episodes through pi05 with the original noise
(torch.manual_seed(episode seed), one draw per call, as T028 rich_extract / attn_extract) and records, per call,
the attention of the 50 action queries (mean over the queries):
  patch      (C, n_steps, 18, 8, 512) f16  attention to the agentview (0–255) and wrist (256–511) SigLIP patches
  mass       (C, n_steps, 18, 8, 7)   f32  share to the 7 input types (SEGMENTS)
  cam3_mass  (C, n_steps, 18, 8)      f32  attention to the empty third camera's 256 keys (masked → ~0; flagged)
plus the base Hooks keys (attn_mass, attn_head, attn_img: T021 definitions) and act_pred for the checks.

Subcommands:
  select    <out>/episodes.csv from the T028 manifest (human rule: per task the lowest-init success + all failures)
  extract   GPU. <cache>/<suite>/<task>/i<NN>_<outcome>.npz, log <cache>/extract.jsonl (resumable)
  check     agreement with the stored attn_head / attn_img / actions → <out>/checks.json
(figures: attn_layer_head_figs.py)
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

from rich_extract import _pearson, load_model, prompt_layout, save_npz  # noqa: E402
from serve.activations import IMG_TOKENS, LAYER_GROUPS, PAD, SEGMENTS, Hooks  # noqa: E402

from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS  # noqa: E402

RICH = Path("/outputs/VLA-shortcut-exps/rich_acts")
OUT = Path("/outputs/VLA-shortcut-exps/experiments/libero_attn_layer_head")
CACHE = Path("/data0/woosung/datasets/VLA-shortcut-exps/cache/t038_attn_layer_head")
JOBS = {"ours-goal-custom-train10": "goal", "ours-spat-custom-train10": "spatial", "ours-obj-custom-train10": "object"}
N_ACTION_STEPS = 10
COLS = [
    "suite", "task", "init", "outcome", "success", "n_calls", "grasp_call", "release_call", "contact_call",
    "instruction", "episode", "job", "seed", "obs_path", "old_out_path", "rich_path", "steps_path", "cache_path", "dir",
]  # fmt: skip


def remap(p: str) -> str:
    """T028 manifest paths predate the 2026-11-27 move of kubectl/ → experiments/."""
    return p.replace("/outputs/VLA-shortcut-exps/kubectl/", "/outputs/VLA-shortcut-exps/experiments/")


def select(out: Path, cache: Path) -> list[dict[str, Any]]:
    with open(RICH / "manifest.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["job"] in JOBS]
    sel = []
    for job, suite in JOBS.items():
        rs = [r for r in rows if r["job"] == job]
        for task in sorted({r["task"] for r in rs}, key=lambda t: int(t[1:])):
            tr = sorted((r for r in rs if r["task"] == task), key=lambda r: int(r["init"]))
            succ = [r for r in tr if r["success"] == "1"]
            fail = [r for r in tr if r["success"] != "1"]
            if not succ:
                raise SystemExit(f"{job} {task}: no successful trial")
            for r in [succ[0], *fail]:
                outcome = "success" if r["success"] == "1" else "fail"
                d = f"{suite}/{task}/i{int(r['init']):02d}_{outcome}"
                sel.append({
                    "suite": suite, "task": task, "init": int(r["init"]), "outcome": outcome,
                    "success": int(r["success"]), "n_calls": int(r["n_calls"]), "grasp_call": r["grasp_call"],
                    "release_call": r["release_call"], "contact_call": r["contact_call"],
                    "instruction": r["instruction"], "episode": r["episode"], "job": job, "seed": "",
                    "obs_path": remap(r["obs_path"]), "old_out_path": remap(r["old_out_path"]),
                    "rich_path": str(RICH / r["path"]), "steps_path": r["steps_path"],
                    "cache_path": str(cache / f"{d}.npz"), "dir": d,
                })  # fmt: skip
    for r in sel:
        for k in ("obs_path", "old_out_path", "rich_path", "steps_path"):
            if not Path(r[k]).exists():
                raise SystemExit(f"missing {k}: {r[k]}")
        with np.load(r["obs_path"]) as z:
            r["seed"] = int(z["seed"])
            if len(z["t"]) != r["n_calls"]:
                raise SystemExit(f"{r['dir']}: {len(z['t'])} calls in obs vs {r['n_calls']} in the manifest")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        w.writerows(sel)
    return sel


def read_episodes(out: Path) -> list[dict[str, str]]:
    with open(out / "episodes.csv", newline="") as f:
        return list(csv.DictReader(f))


class HeadHooks(Hooks):
    """Base T021/T023 hooks + per (denoise step, layer, head) patch attention and input-type mass."""

    def __init__(self, policy: Any):
        super().__init__(policy)
        for i, layer in enumerate(self.exp_layers):
            self.handles.append(layer.self_attn.register_forward_hook(self._attn_head(i)))

    def start(self, seg: torch.Tensor, n_img: int, n_steps: int, chunk: int) -> None:
        super().start(seg, n_img, n_steps, chunk)
        b, dev, n_exp, h = seg.shape[0], seg.device, len(self.exp_layers), self.n_heads
        self.buf["patch"] = torch.zeros(b, n_steps, n_exp, h, 2 * IMG_TOKENS, device=dev)
        self.buf["mass"] = torch.zeros(b, n_steps, n_exp, h, PAD, device=dev)
        self.buf["cam3_mass"] = torch.zeros(b, n_steps, n_exp, h, device=dev)

    def _attn_head(self, i: int) -> Any:
        def hook(_mod: Any, _inp: Any, out: Any) -> None:
            if not self.active:
                return
            w = out[1]
            b, h, _q, k = w.shape
            wq = w.float().mean(2)  # (b, h, k): mean over the 50 action queries
            seg = self.seg[:, None, :k].expand(b, h, k)
            self.buf["mass"][:, self.step, i] = torch.zeros(b, h, PAD + 1, device=w.device).scatter_add_(2, seg, wq)[..., :PAD]
            self.buf["patch"][:, self.step, i] = wq[:, :, : 2 * IMG_TOKENS]
            if self.n_img > 2:
                self.buf["cam3_mass"][:, self.step, i] = wq[:, :, 2 * IMG_TOKENS : 3 * IMG_TOKENS].sum(-1)

        return hook


def run_episode(r: dict[str, str], L: Any, hooks: HeadHooks, tok: Any, dev: str, max_batch: int) -> tuple[dict, dict]:  # noqa: N803
    from serve.engine import LIBERO_IMAGE_MAP, Engine

    with np.load(r["obs_path"]) as z:
        d = {k: z[k] for k in z.files}
    C = len(d["t"])  # noqa: N806
    instruction = str(d["instruction"])
    obs = [{"image": d["image"][k], "image2": d["image2"][k], "state": d["state"][k]} for k in range(C)]
    batch = L.pre(Engine.wire_batch(SimpleNamespace(image_map=LIBERO_IMAGE_MAP), obs, [instruction] * C))
    policy, model = L.policy, L.policy.model
    cfg = policy.config
    torch.manual_seed(int(d["seed"]))
    noise = torch.cat([model.sample_noise((1, cfg.chunk_size, cfg.max_action_dim), dev) for _ in range(C)])
    tokens = batch[OBS_LANGUAGE_TOKENS]
    masks = batch[OBS_LANGUAGE_ATTENTION_MASK].bool()
    n_img = len(cfg.image_features)
    seg, ntok, *_ = prompt_layout(tok, tokens, masks, n_img, cfg.chunk_size)
    seg = seg.to(dev)
    n_steps = int(cfg.num_inference_steps)
    parts: dict[str, list[np.ndarray]] = {}
    chunks = []
    n_sub = -(-C // max_batch)
    size = -(-C // n_sub)
    from rich_extract import _index_batch

    t0 = time.time()
    for lo in range(0, C, size):
        idx = list(range(lo, min(C, lo + size)))
        sub = _index_batch(batch, idx, C) if len(idx) < C else batch
        hooks.start(seg[idx], n_img, n_steps, cfg.chunk_size)
        try:
            with torch.inference_mode():
                chunk = policy.predict_action_chunk(sub, noise=noise[idx])
        except BaseException:
            hooks.active = False
            raise
        o = hooks.stop()
        chunks.append(chunk[:, :N_ACTION_STEPS])
        for k in ("attn_mass", "attn_head", "attn_img", "patch", "mass", "cam3_mass"):
            parts.setdefault(k, []).append(o[k])
    out = {k: np.concatenate(v) for k, v in parts.items()}
    out["patch"] = out["patch"].astype(np.float16)
    sec = time.time() - t0
    act = Engine._post(SimpleNamespace(l=L), torch.cat(chunks))
    out.update(act_pred=act, t=d["t"], seg_ntok=ntok)
    # in-run consistency: the new arrays reproduce the base hooks' T021 keys exactly (same tensors)
    tot = out["mass"].sum(-1) + out["cam3_mass"]
    info: dict[str, Any] = {
        "calls": C, "sec_gpu": round(sec, 2), "n_img": n_img,
        "mass_sum_min": float(out["mass"].sum(-1).min()), "mass_sum_max": float(out["mass"].sum(-1).max()),
        "tot_with_cam3_maxdev": float(np.abs(tot - 1).max()),
        "cam3_mass_max": float(out["cam3_mass"].max()),
        "self_attn_head_maxdiff": float(np.abs(out["mass"].mean(1) - out["attn_head"]).max()),
        "self_attn_mass_maxdiff": float(np.abs(out["mass"].mean(3) - out["attn_mass"]).max()),
    }  # fmt: skip
    st = np.load(r["steps_path"])["action"]
    ref = np.stack([st[k : k + N_ACTION_STEPS] for k in d["t"]])
    info["act_max_diff_recorded"] = float(np.abs(act - ref).max())
    info["act_frac_close_recorded"] = float((np.abs(act - ref).max(-1) < 0.05).mean())
    meta = {
        "dir": r["dir"], "episode": r["episode"], "job": r["job"], "instruction": instruction, "seed": int(d["seed"]),
        "segments": SEGMENTS, "n_steps": n_steps, "n_heads": hooks.n_heads, "n_layers": len(hooks.exp_layers),
        "patch_order": "keys 0-255 agentview (observation.images.image), 256-511 wrist (image2); 16x16 row-major",
        "replay_machine": "VGI-102 GPU 1 (RTX 4090)", "info": info,
    }  # fmt: skip
    out["meta"] = np.asarray(json.dumps(meta))
    return out, info


def cmd_extract(a: argparse.Namespace) -> None:
    out, cache = Path(a.out), Path(a.cache)
    rows = read_episodes(out)
    if a.only:
        rows = [r for r in rows if any(s in r["dir"] for s in a.only.split(","))]
    todo = [r for r in rows if not Path(r["cache_path"]).exists()]
    tic = time.time()
    L, tok = load_model("cuda")  # noqa: N806
    hooks = HeadHooks(L.policy)
    print(f"[t038] {len(todo)}/{len(rows)} to do; load {time.time() - tic:.0f}s", flush=True)
    cache.mkdir(parents=True, exist_ok=True)
    with open(cache / "extract.jsonl", "a") as log:
        for i, r in enumerate(todo, 1):
            t0 = time.time()
            arrays, info = run_episode(r, L, hooks, tok, "cuda", a.max_batch)
            save_npz(Path(r["cache_path"]), arrays)
            mb = Path(r["cache_path"]).stat().st_size / 2**20
            line = {"dir": r["dir"], **info, "sec_total": round(time.time() - t0, 2), "mb": round(mb, 1),
                    "time": time.strftime("%Y-%m-%dT%H:%M:%S")}  # fmt: skip
            log.write(json.dumps(line) + "\n")
            log.flush()
            print(f"[t038] {i}/{len(todo)} {r['dir']} {line['sec_total']}s {mb:.0f}MB "
                  f"act_rec={info['act_max_diff_recorded']:.3g} self={info['self_attn_head_maxdiff']:.2g} "
                  f"cam3={info['cam3_mass_max']:.2g}", flush=True)  # fmt: skip
            if i == 1:
                print(f"[t038] peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    print(f"[t038] wall {time.time() - tic:.0f}s", flush=True)


def group_img(patch: np.ndarray) -> np.ndarray:
    """(C, n, 18, 8, 512) → (C, 3, 512): T021 attn_img definition (mean over steps, heads, layers of a group)."""
    p = patch.astype(np.float32).mean((1, 3))
    return np.stack([p[:, lo:hi].mean(1) for lo, hi in LAYER_GROUPS], 1)


def cmd_check(a: argparse.Namespace) -> None:
    out, cache = Path(a.out), Path(a.cache)
    rows = read_episodes(out)
    logs = {}
    for line in (cache / "extract.jsonl").read_text().splitlines():
        x = json.loads(line)
        logs[x["dir"]] = x
    per = []
    for r in rows:
        z = np.load(r["cache_path"])
        img = group_img(z["patch"])
        head = z["mass"].mean(1)
        res: dict[str, Any] = {"dir": r["dir"]}
        for name, p in (("old", r["old_out_path"]), ("rich", r["rich_path"])):
            o = np.load(p)
            res[f"r_attn_img_{name}"] = _pearson(o["attn_img"][..., :512].astype(np.float32), img)
            res[f"maxdiff_attn_img_{name}"] = float(np.abs(o["attn_img"][..., :512].astype(np.float32) - img).max())
            res[f"r_attn_head_{name}"] = _pearson(o["attn_head"], head)
            res[f"maxdiff_attn_head_{name}"] = float(np.abs(o["attn_head"] - head).max())
            res[f"r_attn_mass_{name}"] = _pearson(o["attn_mass"], z["mass"].mean(3))
            res[f"act_maxdiff_{name}"] = float(np.abs(o["act_pred"] - z["act_pred"]).max())
            if name == "old":
                res["old_cam3_img_max"] = float(o["attn_img"][..., 512:].astype(np.float32).max())
        # the two stored extractions against each other
        o1, o2 = np.load(r["old_out_path"]), np.load(r["rich_path"])
        res["r_attn_head_old_vs_rich"] = _pearson(o1["attn_head"], o2["attn_head"])
        res["r_attn_img_old_vs_rich"] = _pearson(o1["attn_img"][..., :512].astype(np.float32), o2["attn_img"].astype(np.float32))
        lg = logs[r["dir"]]
        res.update({k: lg[k] for k in ("act_max_diff_recorded", "act_frac_close_recorded", "cam3_mass_max",
                                       "tot_with_cam3_maxdev", "self_attn_head_maxdiff", "sec_total", "mb")})
        per.append(res)
    keys = [k for k in per[0] if k != "dir"]
    summ = {k: {"min": float(np.min([p[k] for p in per])), "median": float(np.median([p[k] for p in per])),
                "max": float(np.max([p[k] for p in per]))} for k in keys}  # fmt: skip
    gpu_s = sum(p["sec_total"] for p in per)
    du = sum(f.stat().st_size for f in cache.rglob("*.npz"))
    s = {"episodes": len(per), "gpu_h_episodes": round(gpu_s / 3600, 4), "cache_gb": round(du / 2**30, 3),
         "summary": summ, "per_episode": per}  # fmt: skip
    (out / "checks.json").write_text(json.dumps(s, indent=1))
    print(json.dumps({k: v for k, v in s.items() if k != "per_episode"}, indent=1))


def main() -> None:
    torch.set_num_threads(min(8, torch.get_num_threads()))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("select", "extract", "check"):
        p = sp.add_parser(name)
        p.add_argument("--out", default=str(OUT))
        p.add_argument("--cache", default=str(CACHE))
        if name == "extract":
            p.add_argument("--only", default=None, help="comma list of substrings of the episode dir")
            p.add_argument("--max-batch", type=int, default=32)
    a = ap.parse_args()
    if a.cmd == "select":
        sel = select(Path(a.out), Path(a.cache))
        print(f"{len(sel)} episodes; failures:", [s["dir"] for s in sel if s["outcome"] == "fail"])
    elif a.cmd == "extract":
        cmd_extract(a)
    else:
        cmd_check(a)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    main()
