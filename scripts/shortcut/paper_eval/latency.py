"""Paper table A (VLA-eval brief MI_BRIEF_ABG_twin.md): compute and latency of the inference-time methods on the
official π0.5 LIBERO checkpoint (openpi pi05_libero), one GPU, batch 1, the same LIBERO-PRO Position Object observation.

Methods = the SC_GUIDE specs the PSG-protocol runs used (VLA-eval kvmask/guide/configs.json; ContrastFlow and
Write-Back as in run_bl.sh): π0.5 base, CAG, PSG, ContrastFlow, Write-Back, ko_wall, kow_vg_g075. Each method is
loaded in its own process through the same code path as the policy server (serve/engine.load_any →
common.load_policy, which attaches kvmask/guide_hooks from SC_GUIDE), so the hooks timed are the ones evaluated.

Per method: 10 warm-up queries, then N (default 100) timed queries, each = the engine's single-mode query
(wire obs → preprocessor → predict_action_chunk (prefix + num_inference_steps Euler steps) → postprocessor), with
torch.cuda.synchronize() before and after; the model part (predict_action_chunk alone) is timed inside the same query.
Pass counts per query come from forward pre-hooks on the first decoder layer of the PaliGemma language model (one VLM
prefix pass = one call) and of the Gemma action expert (one expert pass = one call), summed over batch rows
(a pass on a batch of 2 counts 2), and on the SigLIP vision tower. Peak memory = torch.cuda.max_memory_allocated
over the timed queries (reset after warm-up), plus the memory after loading (weights). Before and after each method
the GPU's other compute processes are listed (nvidia-smi): the measurement is kept only when there are none.

  # 1) the observation (sc-layout venv: LIBERO + the T107 PRO scenes)
  python latency.py obs --out OBS.npz
  # 2) the table (VLA-eval venv), on a GPU with no other process
  python latency.py measure --obs OBS.npz --gpu 7 [--n 100]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

OUT = Path(os.environ.get("LAT_OUT", "/outputs/VLA-MI/paper_eval/latency"))
EVAL_SHORTCUT = Path("/workspace/VLA-eval/scripts/shortcut")
EVAL_PY = "/workspace/VLA-eval/.venv/bin/python"
CKPT = "openpi:pi05_libero"
SUITE = "libero_object"
N_ACT = 5
SCENES = Path("/outputs/VLA-MI/circuit_tracing/phase45_pro_twin/scenes.json")  # T107: the PP-O bddl / init per task
CFLOW = {"contrastflow": {"omega": 2.0, "rho": 0.15, "layer": 12, "cameras": [0, 1], "zero_init_k": 1,
                          "register": "/data3/woosung/ext/cf_register_libero_majority.pt"}}
WBACK = {"writeback": {"r": 0.45}}
METHODS = [("π0.5", "base"), ("CAG", "cag"), ("PSG", "psg"), ("ContrastFlow", "cflow"), ("Write-Back", "wback"),
           ("ko_wall", "ko_wall"), ("kow_vg_g075", "kow_vg_g075")]


def spec_of(key: str) -> dict | None:
    cfg = json.loads((EVAL_SHORTCUT / "kvmask" / "guide" / "configs.json").read_text())
    s = cfg.get(key)
    if key == "cflow":
        assert s in (None, CFLOW), s
        return CFLOW
    if key == "wback":
        assert s in (None, WBACK), s
        return WBACK
    return s


# ---------------------------------------------------------------- observation
def obs(a: argparse.Namespace) -> None:
    """PP-O task `--task`, init `--init`: reset, settle 10 no-op steps (gripper open), wire observation (upright
    images 256², 8-d state) as the bench client sends it (bench/core/client.robosuite_obs_to_wire)."""
    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import run_eval as re_
    from common import episode_seed
    from variants.generate import load_init_states

    sc = json.loads(SCENES.read_text())[str(a.task)]
    lib = re_.libero()
    env = lib.LiberoEnv(lib.get_suite(SUITE), a.task, SUITE, obs_type="pixels_agent_pos", observation_height=256,
                        observation_width=256, control_mode="relative", episode_length=280)
    env._task_bddl_file = sc["bddl"]
    env._init_states = load_init_states(sc["init"])
    s = episode_seed(7, 0, a.task, a.init)
    np.random.seed(s % 2**32)
    env.init_state_id = a.init
    o, _ = env.reset(seed=s)
    for _ in range(10):
        o, *_ = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
    sys.path.insert(0, str(EVAL_SHORTCUT))
    from bench.core.client import lerobot_libero_obs_to_wire

    w = lerobot_libero_obs_to_wire(o)
    np.savez(a.out, image=w["image"], image2=w["image2"], state=w["state"], instruction=sc["instr"],
             task=a.task, init=a.init, bddl=sc["bddl"])
    print(a.out, {k: (v.shape, v.dtype) for k, v in w.items()}, sc["instr"])


# ---------------------------------------------------------------- one method (child process)
def child(a: argparse.Namespace) -> None:
    import numpy as np
    import torch

    sys.path.insert(0, str(EVAL_SHORTCUT))
    sys.path.insert(0, str(EVAL_SHORTCUT / "serve"))
    from engine import load_any

    z = np.load(a.obs)
    wire = {"image": z["image"], "image2": z["image2"], "state": z["state"]}
    instr = str(z["instruction"])
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    ld = load_any(CKPT, None, SUITE, N_ACT, "cuda")
    load_s = time.perf_counter() - t0
    torch.cuda.synchronize()
    mem_load = torch.cuda.memory_allocated()
    pol = ld.policy
    pwe = pol.model.paligemma_with_expert
    counts = {"vlm": 0, "expert": 0, "vision": 0, "vlm_calls": 0, "expert_calls": 0}

    def rows(args: tuple, kw: dict) -> int:
        h = args[0] if args else kw.get("hidden_states")
        return int(h.shape[0]) if h is not None and hasattr(h, "shape") else 1

    def pre(name: str):
        def f(_m, args, kw):
            counts[name] += rows(args, kw)
            counts[name + "_calls"] += 1
        return f

    def vis(_m, args, kw):
        counts["vision"] += 1

    pwe.paligemma.model.language_model.layers[0].register_forward_pre_hook(pre("vlm"), with_kwargs=True)
    pwe.gemma_expert.model.layers[0].register_forward_pre_hook(pre("expert"), with_kwargs=True)
    pwe.paligemma.model.vision_tower.register_forward_pre_hook(vis, with_kwargs=True)

    from engine import LIBERO_IMAGE_MAP
    from lerobot.utils.constants import ACTION, OBS_STATE

    def wire_batch() -> dict:  # = serve/engine.Engine.wire_batch for one observation
        b = {}
        for slot, key in LIBERO_IMAGE_MAP.items():
            img = torch.from_numpy(np.stack([wire[slot]])).permute(0, 3, 1, 2).contiguous().type(torch.float32) / 255
            b[key] = img
        b[OBS_STATE] = torch.from_numpy(np.stack([wire["state"]]))
        b["task"] = [instr]
        return b

    def query(i: int) -> tuple[float, float, np.ndarray]:
        torch.manual_seed(1000 + i)
        torch.cuda.synchronize()
        q0 = time.perf_counter()
        batch = ld.pre(wire_batch())
        torch.cuda.synchronize()
        m0 = time.perf_counter()
        with torch.inference_mode():
            chunk = pol.predict_action_chunk(batch)[:, :N_ACT]
        torch.cuda.synchronize()
        m1 = time.perf_counter()
        acts = [ld.env_post({ACTION: ld.post(chunk[:, k])})[ACTION] for k in range(chunk.shape[1])]
        out = torch.stack([x.to("cpu") for x in acts], dim=1).numpy()
        torch.cuda.synchronize()
        q1 = time.perf_counter()
        return 1000 * (q1 - q0), 1000 * (m1 - m0), out

    for i in range(a.warmup):
        query(i)
    for k in counts:
        counts[k] = 0
    torch.cuda.reset_peak_memory_stats()
    full, model = [], []
    for i in range(a.n):
        f, m, out = query(a.warmup + i)
        full.append(f)
        model.append(m)
    per_q = {k: v / a.n for k, v in counts.items()}
    res = {
        "method": a.key, "spec": spec_of(a.key), "n": a.n, "warmup": a.warmup,
        "ms_query_median": statistics.median(full), "ms_model_median": statistics.median(model),
        "ms_query_iqr": [float(np.percentile(full, 25)), float(np.percentile(full, 75))],
        "ms_model_iqr": [float(np.percentile(model, 25)), float(np.percentile(model, 75))],
        "ms_model_mean": statistics.fmean(model), "ms_model_min": min(model), "ms_model_max": max(model),
        "passes_per_query": per_q,
        "peak_alloc_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "alloc_after_load_mib": mem_load / 2**20, "load_s": load_s,
        "num_inference_steps": int(pol.config.num_inference_steps), "chunk_size": int(pol.config.chunk_size),
        "dtype": str(getattr(pol.config, "dtype", None)),
        "attn_vlm": pwe.paligemma.model.language_model.config._attn_implementation,
        "attn_expert": pwe.gemma_expert.model.config._attn_implementation,
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "guide_meta": {k: v for k, v in ld.inf_meta.items() if "guide" in k or k in ("cag", "baseline")},
        "action0": out[0, 0].tolist(),
        "ms_query_all": full, "ms_model_all": model, "pid": os.getpid(),
    }
    Path(a.res).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("method", "ms_query_median", "ms_model_median", "passes_per_query",
                                          "peak_alloc_mib")}, default=str), flush=True)


# ---------------------------------------------------------------- driver
def gpu_procs(gpu: int) -> list[str]:
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    uuid = subprocess.run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader", "-i", str(gpu)],
                          capture_output=True, text=True, env=env).stdout.strip()
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader"],
                          capture_output=True, text=True, env=env).stdout.splitlines()
    return [x for x in apps if x.startswith(uuid)]


def gpu_util(gpu: int) -> str:
    return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu", "--format=csv,noheader",
                           "-i", str(gpu)], capture_output=True, text=True,
                          env=dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID")).stdout.strip()


def measure(a: argparse.Namespace) -> None:
    assert a.gpu not in (0, 2, 3), "GPUs 0, 2, 3 are other people's"
    OUT.mkdir(parents=True, exist_ok=True)
    keys0 = a.methods.split(",") if a.methods else [k for _, k in METHODS]
    log = []
    plan = [(r, k) for r in range(1, a.rounds + 1) for k in (keys0 if r % 2 else keys0[::-1])]  # even rounds reversed
    for rnd, key in plan:
        before = gpu_procs(a.gpu)
        if before and not a.force:
            print(f"[skip] {key}: gpu{a.gpu} busy {before}", flush=True)
            log.append({"method": key, "skipped": before})
            continue
        res = OUT / f"{key}_r{rnd}.json"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID", HF_HUB_OFFLINE="1",
                   OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                   PYTHONPATH=str(Path("/workspace/VLA-activation-masking-train/src")))
        env.pop("SC_GUIDE", None)
        s = spec_of(key)
        if s is not None:
            env["SC_GUIDE"] = json.dumps(s)
            env["SC_GUIDE_LOG"] = str(OUT / f"{key}.guide.json")
        u0 = gpu_util(a.gpu)
        t0 = time.time()
        errf = OUT / f"{key}_r{rnd}.stderr"
        outf = OUT / f"{key}_r{rnd}.stdout"
        with open(errf, "w") as fe, open(outf, "w") as fo:
            proc = subprocess.Popen([EVAL_PY, __file__, "child", "--key", key, "--obs", a.obs, "--res", str(res),
                                     "--n", str(a.n), "--warmup", str(a.warmup)], env=env, stdout=fo, stderr=fe,
                                    text=True)
            seen: set[str] = set()
            while proc.poll() is None:  # any other process on the GPU while this method runs
                seen |= {x.split(",")[1].strip() for x in gpu_procs(a.gpu)} - {str(proc.pid)}
                time.sleep(3)
        stdout = outf.read_text()
        rc = proc.returncode
        if res.exists():
            seen -= {str(json.loads(res.read_text()).get("pid"))}
        print(f"[r{rnd} {key}] rc={rc} {time.time() - t0:.0f}s gpu before: {u0}; other pids during run: "
              f"{sorted(seen) or 'none'}", flush=True)
        print("\n".join(stdout.splitlines()[-1:]), flush=True)
        if rc:
            print(errf.read_text()[-3000:], flush=True)
        if res.exists():
            rr = json.loads(res.read_text())
            rr["other_pids_during"] = sorted(seen)
            rr["gpu_before"] = u0
            res.write_text(json.dumps(rr, indent=1, default=str))
        log.append({"round": rnd, "method": key, "rc": rc, "others_before": before, "other_pids_during": sorted(seen),
                    "gpu_before": u0})
    (OUT / f"run_{time.strftime('%m%d_%H%M')}.json").write_text(json.dumps(log, indent=1))
    table(a)


def table(_a: argparse.Namespace) -> None:
    import numpy as np

    rows = []
    base = None
    for name, key in METHODS:
        rs = [json.loads(f.read_text()) for f in sorted(OUT.glob(f"{key}_r*.json"))]
        rs = [x for x in rs if not x.get("other_pids_during")]  # only runs with the GPU to itself
        if not rs:
            continue
        r = dict(rs[0])
        mq = [v for x in rs for v in x["ms_query_all"]]
        mm = [v for x in rs for v in x["ms_model_all"]]
        r.update(ms_query_median=statistics.median(mq), ms_model_median=statistics.median(mm),
                 ms_model_iqr=[float(np.percentile(mm, 25)), float(np.percentile(mm, 75))], n=len(mm),
                 round_medians=[round(statistics.median(x["ms_model_all"]), 1) for x in rs],
                 peak_alloc_mib=max(x["peak_alloc_mib"] for x in rs), rounds=len(rs))
        assert all(x["passes_per_query"] == rs[0]["passes_per_query"] for x in rs), key
        if key == "base":
            base = r
        rows.append((name, r))
    if not rows:
        print("no results")
        return
    gpu = rows[0][1]["gpu"]
    lines = [f"GPU: {gpu} · batch 1 · bf16 · {rows[0][1]['num_inference_steps']} Euler steps · "
             f"median of {rows[0][1]['n']} queries ({rows[0][1]['rounds']} rounds, {rows[0][1]['warmup']} warm-up each, "
             f"method order reversed in even rounds) · one PP-O observation", "",
             "| 방법 | ms/query (전체) | ms/query (모델) [IQR] | 라운드별 모델 중앙값 | π0.5 대비 | VLM prefix pass | expert pass | SigLIP pass | peak 메모리 (GiB) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, r in rows:
        p = r["passes_per_query"]
        rel = f"×{r['ms_model_median'] / base['ms_model_median']:.2f}" if base else "—"
        lines.append(f"| {name} | {r['ms_query_median']:.1f} | {r['ms_model_median']:.1f} "
                     f"[{r['ms_model_iqr'][0]:.1f}, {r['ms_model_iqr'][1]:.1f}] | "
                     f"{' / '.join(map(str, r['round_medians']))} | {rel} | {p['vlm']:g} | {p['expert']:g} | "
                     f"{p['vision']:g} | {r['peak_alloc_mib'] / 1024:.2f} |")
    md = "\n".join(lines)
    (OUT / "A_latency.md").write_text(md + "\n")
    print(md)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("obs")
    p.add_argument("--out", required=True)
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--init", type=int, default=0)
    p = sub.add_parser("measure")
    p.add_argument("--obs", required=True)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--methods", default="")
    p.add_argument("--force", action="store_true")
    p.add_argument("--rounds", type=int, default=2)
    p = sub.add_parser("child")
    p.add_argument("--key", required=True)
    p.add_argument("--obs", required=True)
    p.add_argument("--res", required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    sub.add_parser("table")
    a = ap.parse_args()
    {"obs": obs, "measure": measure, "child": child, "table": table}[a.cmd](a)


if __name__ == "__main__":
    main()
