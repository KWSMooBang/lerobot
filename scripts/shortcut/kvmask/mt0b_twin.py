"""KV-masking stage 0-b: do visual perturbations make the policy fail by erasing the *goal* in the image values?

Perturbations (perturb.py, LIBERO-Plus-style on vanilla LIBERO): agentview camera pose, scene lighting, agentview image
noise. Twin render: at every policy call the same simulator state is also rendered unperturbed; patch_hooks
"source": "twin" runs that clean prefix and patches the perturbed run's image keys/values (VLM layers 8–17, where the
action expert reads the instruction, T087 / T091) with
  vfull      all of Δv = v_clean − v_pert (values only)          → does this path mediate the failure at all?
  vgoal<k>   Δv inside the goal subspace U_k                      → the instruction / goal content was lost
  vrest<k>   Δv outside it (Δv (I − U Uᵀ))                         → the scene / geometry content was wrong
  vrand<k>   Δv inside a random k-dim subspace                     → control for vgoal
  rec        no patch; records Δv's second moment (share: how much of Δv lies inside U_k vs a random subspace)
  kvfull     keys and values (reference: also where to look)
U_k = top-k eigenvectors, per VLM layer, of the second moment of v_B − v_A at image tokens over follow pairs
(T091 pairs, official checkpoint; T058: the goal signal sits in 16–64 of the 256 value dimensions).

Steps:
  basis-run   record Δv = v_B − v_A (image tokens, layers 8–17) on follow pairs, closed-loop, no patch
  basis       eigendecompose → <OUT>/basis/U.npz (U8..U17, 256 × 256 each, columns by eigenvalue)
  calib       unperturbed + each perturbation on the suites' own tasks (C0), no twin: success per perturbation
  run         chosen perturbations × conditions (twin)
  summarize

Usage: python mt0b_twin.py <step> --gpu 1 [--perts yaw30,dim,...] [--conds vfull,vgoal32,...] [--no-lock]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "circuit"))
sys.path.insert(0, str(HERE.parent / "sae"))

P30 = Path("/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase30")
OUT = Path("/outputs/VLA-shortcut-exps/analysis/kvmask/mt0/b_twin")
CKPT = "openpi:pi05_libero"
READ = list(range(8, 18))  # official pi05_libero: the action expert reads the instruction at image KV 8–17 (T091)
PERTS = {
    "none": {},
    "yaw15": {"camera": {"yaw": 15}}, "yaw30": {"camera": {"yaw": 30}}, "yaw-30": {"camera": {"yaw": -30}},
    "pitch15": {"camera": {"pitch": 15}}, "dist1.3": {"camera": {"dist": 1.3}},
    "dim": {"light": {"diffuse": 0.25, "ambient": 0.0}}, "warm": {"light": {"color": [1.3, 0.7, 0.4]}},
    "side": {"light": {"dir": [1, 0, -0.3]}},
    "noise20": {"noise": {"gaussian": 20}}, "noise40": {"noise": {"gaussian": 40}},
    # stronger levels (2026-12-19 calibration: the levels above leave success at 0.73–1.0)
    "yaw45": {"camera": {"yaw": 45}}, "yaw-45": {"camera": {"yaw": -45}}, "yaw60": {"camera": {"yaw": 60}},
    "pitch30": {"camera": {"pitch": 30}}, "dist1.6": {"camera": {"dist": 1.6}},
    "dim10": {"light": {"diffuse": 0.1, "ambient": 0.0}}, "warm2": {"light": {"color": [1.6, 0.5, 0.2]}},
    "noise80": {"noise": {"gaussian": 80}},
}


def patch_spec(cond: str) -> dict | None:
    if cond == "base":
        return None
    if cond == "twinnoop":  # the twin pass runs, nothing is patched (= base bitwise; checks the twin render)
        return {"source": "twin", "kv": [{"layers": READ, "region": "img", "apply": False}]}
    if cond == "rec":  # no patch; record Δv = v_clean − v_pert (image tokens, read layers) → share inside U_k
        return {"source": "twin", "kv": [{"layers": READ, "region": "img", "part": "v", "apply": False,
                                          "record": "{JD}/dv.npz"}]}
    if cond == "kvfull":
        return {"source": "twin", "kv": [{"layers": READ, "region": "img"}]}
    if cond == "vfull":
        return {"source": "twin", "kv": [{"layers": READ, "region": "img", "part": "v"}]}
    for pre, extra in (("vgoal", {}), ("vrest", {"proj_complement": True}), ("vrand", None)):
        if cond.startswith(pre):
            k = int(cond[len(pre):])
            kv = {"layers": READ, "region": "img", "part": "v", "k": k}
            if extra is None:
                kv["proj_random"] = 0
            else:
                kv.update(proj=str(OUT / "basis" / "U.npz"), **extra)
            return {"source": "twin", "kv": [kv]}
    raise ValueError(cond)


def _run_jobs(a: argparse.Namespace, jobs: list[tuple[Path, list[str], dict]]) -> None:
    from collect import gpu_lock

    print(f"{len(jobs)} jobs", flush=True)
    base = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), MUJOCO_EGL_DEVICE_ID=str(a.gpu))
    base.setdefault("OMP_NUM_THREADS", "4")

    def one(job: tuple) -> None:
        jd, cmd, env_extra = job
        if (jd / "DONE").exists():
            return
        jd.mkdir(parents=True, exist_ok=True)
        (jd / "job.json").write_text(json.dumps(dict(cmd=cmd, env=env_extra), indent=1))
        t0 = time.time()
        with open(jd / "run.log", "a") as f:
            rc = subprocess.run([sys.executable, *cmd], env=dict(base, **env_extra), stdout=f,
                                stderr=subprocess.STDOUT, check=False).returncode
        if rc == 0:
            (jd / "DONE").touch()
        print(f"[{'ok' if rc == 0 else f'FAIL rc={rc}'}] {jd.relative_to(OUT)} {time.time() - t0:.0f}s "
              f"{time.strftime('%H:%M:%S')}", flush=True)

    with ExitStack() as stack:
        if not a.no_lock:
            gpu_lock(stack, [a.gpu], allow_any=True)
        with ThreadPoolExecutor(a.jobs) as pool:
            list(pool.map(one, jobs))


def eval_cmd(suite: str, jd: Path, a: argparse.Namespace) -> list[str]:
    from phase26_pairs import ckpt_args

    return [str(HERE.parent / "run_eval.py"), "--policy", "pi05", "--suite", suite, "--condition", "C0",
            "--instr-set", str(HERE.parent / "instructions" / f"{suite}.json"), "--tasks", a.tasks,
            "--episodes", str(a.episodes), "--video", a.video, "--out", str(jd), *ckpt_args(CKPT)]


def basis_run(a: argparse.Namespace) -> None:
    import pandas as pd

    from phase26_pairs import ckpt_args

    bp = pd.read_csv(P30 / "baseline_pairs.csv").set_index("id")
    pairs = pd.read_csv(P30 / "pairs.csv").set_index("id")
    ids = [i for i in bp.index if bp.loc[i, "pair_class"] == "follow"]
    jobs = []
    for i in ids:
        r = pairs.loc[i]
        jd = OUT / "basis" / "rec" / i
        spec = {"source_map": {r["instr_a"]: r["instr_b"]},
                "kv": [{"layers": READ, "region": "img", "part": "v", "apply": False, "record": str(jd / "dv.npz")}]}
        cmd = [str(HERE.parent / "run_eval.py"), "--policy", "pi05", "--suite", r["suite"], "--condition", "custom",
               "--variants-dir", str(P30 / "variants"), "--variants", f"t_{i}", "--episodes", str(a.basis_episodes),
               "--video", "none", "--out", str(jd), *ckpt_args(CKPT)]
        jobs.append((jd, cmd, {"SC_PATCH": json.dumps(spec)}))
    _run_jobs(a, jobs)


def basis(_a: argparse.Namespace) -> None:
    import numpy as np

    m2 = {L: 0.0 for L in READ}
    n = {L: 0 for L in READ}
    files = sorted((OUT / "basis" / "rec").glob("*/dv.npz"))
    for f in files:
        z = np.load(f)
        for L in READ:
            m2[L] = m2[L] + z[f"m2_{L}"]
            n[L] += int(z[f"n_{L}"])
    out, info = {}, {}
    for L in READ:
        w, V = np.linalg.eigh(m2[L] / max(n[L], 1))
        order = np.argsort(w)[::-1]
        w, V = w[order], V[:, order]
        out[f"U{L}"] = V.astype(np.float32)
        out[f"w{L}"] = w
        c = np.cumsum(w) / w.sum()
        info[L] = {k: round(float(c[k - 1]), 3) for k in (1, 4, 16, 32, 64, 128)}
    np.savez(OUT / "basis" / "U.npz", **out)
    (OUT / "basis" / "energy.json").write_text(json.dumps({"files": len(files), "cum_energy": info}, indent=1))
    print(f"{len(files)} recordings; cumulative energy of top-k directions per layer:")
    for L, d in info.items():
        print(L, d)


def calib(a: argparse.Namespace) -> None:
    jobs = []
    for p in a.perts.split(","):
        for s in a.suites.split(","):
            jd = OUT / "calib" / s / p
            env = {"SC_PERTURB": json.dumps(PERTS[p])} if PERTS[p] else {}
            jobs.append((jd, eval_cmd(s, jd, a), env))
    _run_jobs(a, jobs)


def run(a: argparse.Namespace) -> None:
    jobs = []
    for p in a.perts.split(","):
        for s in a.suites.split(","):
            for c in a.conds.split(","):
                jd = OUT / "run" / s / p / c
                env = {"SC_PERTURB": json.dumps(PERTS[p])}
                if (spec := patch_spec(c)) is not None:
                    env.update(SC_PATCH=json.dumps(spec).replace("{JD}", str(jd)),
                               SC_PATCH_LOG=str(jd / "patch_log.json"))
                jobs.append((jd, eval_cmd(s, jd, a), env))
    _run_jobs(a, jobs)


def share(_a: argparse.Namespace) -> None:
    """Share of the twin difference Δv (rec runs) inside the goal subspace U_k vs a random k-dim subspace."""
    import numpy as np

    U = np.load(OUT / "basis" / "U.npz")
    out = {}
    for f in sorted(OUT.glob("run/*/*/rec/dv.npz")):
        z = np.load(f)
        key = "/".join(f.parent.parent.relative_to(OUT / "run").parts)
        res = {}
        for k in (16, 32, 64):
            g = r = tot = 0.0
            for L in READ:
                m2 = z[f"m2_{L}"]
                Q, _ = np.linalg.qr(np.random.default_rng(L).standard_normal((m2.shape[0], k)))
                Uk = U[f"U{L}"][:, :k]
                g += float(np.trace(Uk.T @ m2 @ Uk))
                r += float(np.trace(Q.T @ m2 @ Q))
                tot += float(np.trace(m2))
            res[f"k{k}"] = {"goal": round(g / tot, 3), "random": round(r / tot, 3)}
        out[key] = res
    # the perturbation's own principal subspace (Goal yaw30 + pitch15) vs U_k: overlap and cross-captured energy
    recs = [OUT / "run" / "libero_goal" / p / "rec" / "dv.npz" for p in ("yaw30", "pitch15")]
    if all(f.exists() for f in recs):
        P = {L: sum(np.load(f)[f"m2_{L}"] for f in recs) for L in READ}
        G = {L: sum(np.load(f)[f"m2_{L}"] for f in sorted((OUT / "basis" / "rec").glob("*/dv.npz"))) for L in READ}
        Vp = {}
        for L in READ:
            w, V = np.linalg.eigh(P[L])
            Vp[L] = V[:, np.argsort(w)[::-1]]
        np.savez(OUT / "basis" / "Upert.npz", **{f"U{L}": Vp[L].astype(np.float32) for L in READ})
        cross = {}
        for k in (16, 32, 64):
            tg = sum(np.trace(G[L]) for L in READ)
            cross[f"k{k}"] = {
                "overlap": round(float(np.mean([np.linalg.norm(U[f"U{L}"][:, :k].T @ Vp[L][:, :k]) ** 2 / k
                                                for L in READ])), 3),
                "goal_dv_in_pert_topk": round(float(sum(np.trace(Vp[L][:, :k].T @ G[L] @ Vp[L][:, :k])
                                                        for L in READ) / tg), 3),
                "goal_dv_in_own_topk": round(float(sum(np.trace(U[f"U{L}"][:, :k].T @ G[L] @ U[f"U{L}"][:, :k])
                                                       for L in READ) / tg), 3)}
        out["_pert_vs_goal_subspace"] = cross
    (OUT / "twin_share.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def summarize(_a: argparse.Namespace) -> None:
    import pandas as pd

    rows = []
    for ep in sorted(OUT.glob("*/*/*/episodes.jsonl")) + sorted(OUT.glob("run/*/*/*/episodes.jsonl")):
        rel = ep.parent.relative_to(OUT).parts
        stage = rel[0]
        if stage not in ("calib", "run"):
            continue
        suite, pert = rel[1], rel[2]
        cond = rel[3] if stage == "run" else "base"
        for line in ep.read_text().splitlines():
            e = json.loads(line)
            rows.append(dict(stage=stage, suite=suite, pert=pert, cond=cond, task=e["task_id"], init=e["init_idx"],
                             success=bool(e["success_orig"])))
    if not rows:
        print("no episodes yet")
        return
    df = pd.DataFrame(rows).drop_duplicates()
    df.to_csv(OUT / "episodes.csv", index=False)
    t = df.groupby(["stage", "suite", "pert", "cond"]).success.agg(["mean", "size"]).round(3)
    t.to_csv(OUT / "by_cond.csv")
    print(t.to_string())
    # recovery on the episodes that fail under the perturbation (calib base, same task × init)
    cb = df[df.stage == "calib"].set_index(["suite", "pert", "task", "init"]).success
    rr = df[df.stage == "run"].copy()
    rr["base_ok"] = [cb.get((r.suite, r.pert, r.task, r.init)) for r in rr.itertuples()]
    fail = rr[rr.base_ok == False]  # noqa: E712
    if len(fail):
        rec = fail.groupby(["suite", "pert", "cond"]).success.agg(["mean", "size"]).round(3)
        rec.columns = ["recovered", "n_fail_eps"]
        rec.to_csv(OUT / "recovery.csv")
        print("\nrecovery on episodes that fail under the perturbation:\n" + rec.to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["basis-run", "basis", "calib", "run", "summarize", "share"])
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--suites", default="libero_goal,libero_object")
    ap.add_argument("--tasks", default="0-9")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--basis-episodes", type=int, default=2)
    ap.add_argument("--perts", default=",".join(PERTS))
    ap.add_argument("--conds", default="base,vfull,vgoal32,vrest32,vrand32,kvfull")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--video", default="first:1")
    ap.add_argument("--no-lock", action="store_true")
    a = ap.parse_args()
    {"basis-run": basis_run, "basis": basis, "calib": calib, "run": run, "summarize": summarize,
     "share": share}[a.cmd](a)


if __name__ == "__main__":
    main()
