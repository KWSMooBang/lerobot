"""T047: action-expert attention per denoising step (10) × layer (18) × head (8), LIBERO Goal/Spatial/Object/Long.

Replays the stored policy inputs (T021 attn_obs npz) through pi05 (lerobot/pi05_libero_finetuned) with the original
noise (torch.manual_seed(episode seed), one draw per call: T028 rich_extract / T038 attn_layer_head) and records,
per call, the attention of the 50 action queries (mean over the queries):
  mass      (C, 10, 18, 8, 7)        f32  share to the 7 input types (SEGMENTS), every step × layer × head
  img       (C, 10, 18, 512)         f16  attention to the agentview (0–255) and wrist (256–511) patches, head mean
  img_head  (C, 10, len(HEAD_LAYERS), 8, 512) f16  the same per head for HEAD_LAYERS (the main image-head layers)
plus the base Hooks keys (attn_mass, attn_head: T021 definitions) and act_pred, t for the checks.

Episodes: T028 rich_acts train10 of Goal, Spatial, Object, Long (400) + Goal cand31 (310).

Subcommands:
  select    <out>/episodes.csv from the T028 manifest
  extract   GPU. <cache>/<suite>/<task>/<episode>.npz, log <cache>/extract.jsonl (resumable)
  check     agreement with the stored actions, T028 attn_mass / attn_head, and T038 → <out>/checks.json
(analyses and figures: denoise_attn_figs.py)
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
from serve.activations import IMG_TOKENS, PAD, SEGMENTS, Hooks  # noqa: E402

from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS  # noqa: E402

RICH = Path("/outputs/VLA-shortcut-exps/rich_acts")
T038 = Path("/outputs/VLA-shortcut-exps/experiments/libero_attn_layer_head")
OUT = Path("/outputs/VLA-shortcut-exps/experiments/denoise_attention")
CACHE = Path("/data0/woosung/datasets/VLA-shortcut-exps/cache/t047_denoise_attn")
# (set, job) → (suite, group)
JOBS = {
    ("goal", "ours-goal-custom-train10"): ("goal", "train10"),
    ("libero3", "ours-spat-custom-train10"): ("spatial", "train10"),
    ("libero3", "ours-obj-custom-train10"): ("object", "train10"),
    ("libero3", "ours-l10-custom-train10"): ("long", "train10"),
    ("goal", "ours-goal-custom-cand31"): ("goal", "cand31"),
}
HEAD_LAYERS = (0, 2, 3, 4, 7, 8, 13, 14)
N_ACTION_STEPS = 10
COLS = [
    "suite", "group", "task", "init", "success", "outcome", "outcome3", "n_calls", "grasp_call", "release_call",
    "contact_call", "instruction", "episode", "job", "seed", "obs_path", "rich_path", "steps_path", "t038_path",
    "cache_path", "dir",
]  # fmt: skip


def remap(p: str) -> str:
    """T028 manifest paths predate the 2026-11-27 move of kubectl/ → experiments/."""
    return p.replace("/outputs/VLA-shortcut-exps/kubectl/", "/outputs/VLA-shortcut-exps/experiments/")


CAND31_EPISODES = Path(
    "/workspace/VLA-shortcut-exps-kubectl/out/runs/bench-pi05lib-cand31/jobs/ours-goal-custom-cand31/episodes.jsonl"
)


def cand31_outcomes() -> dict[str, str]:
    """libero_goal_composition _raw/scripts/attn/attn_plots.outcome, keyed by the T028 episode name g<NN>_i<II>:
    new = the new goal reached; trained = not, but a training task's goal reached that was neither already true at
    the start nor the same predicate as the new goal; nothing = neither."""
    res = {}
    for line in CAND31_EPISODES.read_text().splitlines():
        e = json.loads(line)
        m = e["variant_meta"]
        same = {n for n, g in m["track_goals"].items() if g == m["goal"]}
        init = set(e.get("goals_initial") or [])
        reached = {
            n for n, s in (e.get("goals_reached") or {}).items() if s is not None and n not in init | same
        }
        o = "new" if e["success_new"] else ("trained" if reached else "nothing")
        res[f"{e['variant']}_i{int(e['init_idx']):02d}"] = o
    return res


def outcome3(r: dict[str, str], group: str, cand: dict[str, str]) -> str:
    """train10: success / fail. cand31: new / trained / nothing (cand31_outcomes)."""
    if group == "train10":
        return "success" if r["success"] == "1" else "fail"
    return cand[r["episode"]]


def select(out: Path, cache: Path) -> list[dict[str, Any]]:
    with open(RICH / "manifest.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if (r["set"], r["job"]) in JOBS]
    cand = cand31_outcomes()
    t038 = {}
    if (T038 / "episodes.csv").exists():
        with open(T038 / "episodes.csv", newline="") as f:
            t038 = {(r["job"], r["episode"]): r["cache_path"] for r in csv.DictReader(f)}
    sel = []
    for r in rows:
        suite, group = JOBS[(r["set"], r["job"])]
        d = f"{suite}_{group}/{r['task']}/{r['episode']}"
        sel.append({
            "suite": suite, "group": group, "task": r["task"], "init": int(r["init"]), "success": int(r["success"]),
            "outcome": r["outcome"], "outcome3": outcome3(r, group, cand), "n_calls": int(r["n_calls"]),
            "grasp_call": r["grasp_call"], "release_call": r["release_call"], "contact_call": r["contact_call"],
            "instruction": r["instruction"], "episode": r["episode"], "job": r["job"], "seed": "",
            "obs_path": remap(r["obs_path"]), "rich_path": str(RICH / r["path"]), "steps_path": r["steps_path"],
            "t038_path": t038.get((r["job"], r["episode"]), ""), "cache_path": str(cache / f"{d}.npz"), "dir": d,
        })  # fmt: skip
    for r in sel:
        for k in ("obs_path", "rich_path", "steps_path"):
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


class StepHooks(Hooks):
    """Base T021 hooks + per (denoise step, layer, head) input-type mass and image-patch attention."""

    def __init__(self, policy: Any):
        super().__init__(policy)
        self.head_slot = {L: j for j, L in enumerate(HEAD_LAYERS)}
        for i, layer in enumerate(self.exp_layers):
            self.handles.append(layer.self_attn.register_forward_hook(self._attn_head(i)))

    def start(self, seg: torch.Tensor, n_img: int, n_steps: int, chunk: int) -> None:
        super().start(seg, n_img, n_steps, chunk)
        b, dev, n_exp, h = seg.shape[0], seg.device, len(self.exp_layers), self.n_heads
        self.buf["mass"] = torch.zeros(b, n_steps, n_exp, h, PAD, device=dev)
        self.buf["img"] = torch.zeros(b, n_steps, n_exp, 2 * IMG_TOKENS, device=dev)
        self.buf["img_head"] = torch.zeros(b, n_steps, len(HEAD_LAYERS), h, 2 * IMG_TOKENS, device=dev)

    def _attn_head(self, i: int) -> Any:
        def hook(_mod: Any, _inp: Any, out: Any) -> None:
            if not self.active:
                return
            w = out[1]
            b, h, _q, k = w.shape
            wq = w.float().mean(2)  # (b, h, k): mean over the 50 action queries
            seg = self.seg[:, None, :k].expand(b, h, k)
            m = torch.zeros(b, h, PAD + 1, device=w.device).scatter_add_(2, seg, wq)
            self.buf["mass"][:, self.step, i] = m[..., :PAD]
            p = wq[:, :, : 2 * IMG_TOKENS]
            self.buf["img"][:, self.step, i] = p.mean(1)
            if i in self.head_slot:
                self.buf["img_head"][:, self.step, self.head_slot[i]] = p

        return hook


def run_episode(
    r: dict[str, str],
    L: Any,  # noqa: N803
    hooks: StepHooks,
    tok: Any,
    dev: str,
    max_batch: int,  # noqa: N803
) -> tuple[dict, dict]:  # noqa: N803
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
        for k in ("attn_mass", "attn_head", "mass", "img", "img_head"):
            parts.setdefault(k, []).append(o[k])
    out = {k: np.concatenate(v) for k, v in parts.items()}
    out["img"] = out["img"].astype(np.float16)
    out["img_head"] = out["img_head"].astype(np.float16)
    sec = time.time() - t0
    act = Engine._post(SimpleNamespace(l=L), torch.cat(chunks))
    out.update(act_pred=act, t=d["t"], seg_ntok=ntok)
    info: dict[str, Any] = {
        "calls": C, "sec_gpu": round(sec, 2), "n_img": n_img,
        "mass_sum_min": float(out["mass"].sum(-1).min()), "mass_sum_max": float(out["mass"].sum(-1).max()),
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
        "head_layers": list(HEAD_LAYERS),
        "patch_order": "keys 0-255 agentview (observation.images.image), 256-511 wrist (image2); 16x16 row-major",
        "step_time": "step k evaluates v at flow time t = 1 - k/10 (t=1 pure noise, clean at t=0)",
        "replay_machine": "VGI-102 GPU 4 (RTX 4090)", "info": info,
    }  # fmt: skip
    out["meta"] = np.asarray(json.dumps(meta))
    return out, info


def cmd_extract(a: argparse.Namespace) -> None:
    out, cache = Path(a.out), Path(a.cache)
    rows = read_episodes(out)
    if a.only:
        rows = [r for r in rows if any(s in r["dir"] for s in a.only.split(","))]
    if a.limit:
        rows = rows[: a.limit]
    todo = [r for r in rows if not Path(r["cache_path"]).exists()]
    tic = time.time()
    L, tok = load_model("cuda")  # noqa: N806
    hooks = StepHooks(L.policy)
    print(f"[t047] {len(todo)}/{len(rows)} to do; load {time.time() - tic:.0f}s", flush=True)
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
            print(f"[t047] {i}/{len(todo)} {r['dir']} {line['sec_total']}s {mb:.0f}MB "
                  f"act_rec={info['act_max_diff_recorded']:.3g} self={info['self_attn_head_maxdiff']:.2g}", flush=True)  # fmt: skip
            if i == 1:
                print(f"[t047] peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    print(f"[t047] wall {time.time() - tic:.0f}s", flush=True)


def check_one(r: dict[str, str]) -> dict[str, Any]:
    z = np.load(r["cache_path"])
    mass = z["mass"]
    o = np.load(r["rich_path"])
    res: dict[str, Any] = {"dir": r["dir"]}
    res["act_maxdiff_rich"] = float(np.abs(o["act_pred"] - z["act_pred"]).max())
    res["r_attn_mass_rich"] = _pearson(o["attn_mass"], mass.mean(3))
    res["maxdiff_attn_mass_rich"] = float(np.abs(o["attn_mass"] - mass.mean(3)).max())
    res["r_attn_head_rich"] = _pearson(o["attn_head"], mass.mean(1))
    res["maxdiff_attn_head_rich"] = float(np.abs(o["attn_head"] - mass.mean(1)).max())
    if r["t038_path"]:
        t = np.load(r["t038_path"])
        tm, tp = t["mass"], t["patch"].astype(np.float32)
        res["r_mass_t038"] = _pearson(tm, mass)
        res["maxdiff_mass_t038"] = float(np.abs(tm - mass).max())
        img = z["img"].astype(np.float32)
        res["r_img_t038"] = _pearson(tp.mean(3), img)
        res["maxdiff_img_t038"] = float(np.abs(tp.mean(3) - img).max())
        ih = z["img_head"].astype(np.float32)
        tph = tp[:, :, list(HEAD_LAYERS)]
        res["r_img_head_t038"] = _pearson(tph, ih)
        res["maxdiff_img_head_t038"] = float(np.abs(tph - ih).max())
        res["act_maxdiff_t038"] = float(np.abs(t["act_pred"] - z["act_pred"]).max())
    return res


def cmd_check(a: argparse.Namespace) -> None:
    from concurrent.futures import ProcessPoolExecutor

    out, cache = Path(a.out), Path(a.cache)
    rows = read_episodes(out)
    logs = {}
    for line in (cache / "extract.jsonl").read_text().splitlines():
        x = json.loads(line)
        logs[x["dir"]] = x  # last line per episode wins
    with ProcessPoolExecutor(a.workers) as ex:
        per = list(ex.map(check_one, rows, chunksize=4))
    for res, r in zip(per, rows, strict=True):
        lg = logs[r["dir"]]
        res.update({k: lg[k] for k in ("act_max_diff_recorded", "act_frac_close_recorded", "self_attn_head_maxdiff",
                                       "self_attn_mass_maxdiff", "mass_sum_min", "mass_sum_max", "sec_total", "mb")})  # fmt: skip
        res["suite_group"] = f"{r['suite']}_{r['group']}"
    keys = sorted({k for p in per for k in p if k not in ("dir", "suite_group")})

    def summ(ps: list[dict]) -> dict:
        return {k: {"min": float(np.min(v)), "median": float(np.median(v)), "max": float(np.max(v)), "n": len(v)}
                for k in keys if (v := [p[k] for p in ps if k in p])}  # fmt: skip

    gpu_s = sum(p["sec_total"] for p in per)
    du = sum(f.stat().st_size for f in cache.rglob("*.npz"))
    s = {"episodes": len(per), "calls": int(sum(int(r["n_calls"]) for r in rows)),
         "gpu_h_episodes": round(gpu_s / 3600, 4), "cache_gb": round(du / 2**30, 3), "summary": summ(per),
         "by_suite_group": {g: summ([p for p in per if p["suite_group"] == g]) for g in sorted({p["suite_group"] for p in per})},
         "per_episode": per}  # fmt: skip
    (out / "checks.json").write_text(json.dumps(s, indent=1))
    print(json.dumps({k: v for k, v in s.items() if k not in ("per_episode", "by_suite_group")}, indent=1))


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
            p.add_argument("--limit", type=int, default=0)
            p.add_argument("--max-batch", type=int, default=32)
        if name == "check":
            p.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "select":
        sel = select(Path(a.out), Path(a.cache))
        import collections

        print(len(sel), "episodes", collections.Counter((s["suite"], s["group"], s["outcome3"]) for s in sel))
        print("with T038:", sum(bool(s["t038_path"]) for s in sel))
    elif a.cmd == "extract":
        cmd_extract(a)
    else:
        cmd_check(a)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    main()
