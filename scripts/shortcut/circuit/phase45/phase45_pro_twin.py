"""T107 (phase45): the actual LIBERO-PRO Position Object failures of the official π0.5 (openpi pi05_libero), closed-loop
twin patching — the VLA-eval session's Exp (1) (MI_BRIEF_ABG_twin.md), decisions by the user 2026-12-28:
seed-17 reproduced failures only; donor (b) = the original LIBERO-Object init with the target at its new place,
rendered as a twin; GPUs 6 and 7.

Scenes. PP-O is LIBERO-PRO's `libero_object_swap` block (bddl + init file of each task, as the PSG-protocol runs used
them): in every task the target and one other object (the *partner*) exchange their slots, so the partner sits on the
target's training place; the other objects keep their slots (independent per-init jitter, ≤ 3 cm). `scenes` measures
this per task × init from the settled scenes (original LIBERO-Object init vs PRO init).

Selection (no selection on the evaluation seed). The PSG-protocol base run (seed 7, VLA-eval) gives the first close of
every (task, init); `sel` re-runs base here with seed 17 on the PRO scenes. The failure set S = (task, init) whose first
close is a non-target object in both runs and that failed in both; up to N_PER_TASK per task (random.Random(107)).
Every condition, base included, is then evaluated with seed 27, so the base rate on S at seed 27 is an honest zero point.
Harm recipients R: the PRO scene with the partner removed (physically parked off camera at PARK) — the scene donor (a)
draws; `hsel` runs base there with seed 17 (inits 0–24), `hsel2` adds inits 25–49 for the tasks with at least one such
success in 0–24 (tasks 2, 3, 4, 7 had none); R = the successes whose first close is the target, up to N_HARM_PER_TASK
per task; evaluated with seed 27.

Donors (twin env in lock-step: the real env's state and render-time kinematics at every policy call, redrawn; same init,
same noise seed; the donor prefix comes from the donor observation, only the chosen slice is copied):
  (a) the OOD scene with the partner drawn at PARK (off both cameras): the shortcut cue removed, everything else equal;
  (b) the OOD scene with the partner drawn at an empty, visible spot away from the training place (bplace): the
      training place is empty but no object is missing. (User, 2026-12-28: in this swap block the brief's (b) — the
      original init with the target moved and the partner removed — is (a) up to the per-init jitter of the other
      objects, ≤ 3.3 cm, so (b) was redefined this way.)
Window: only the policy calls that start before the first gripper close (patch_hooks when {"ever_closed": false}).
Conditions per donor X ∈ {a, b} on S:
  X_wV wrist (cam2) values L8–17 (main) · X_wK wrist keys L8–17 · X_wKV wrist keys + values L0–17 ·
  X_aV agentview (cam1) values L8–17 · X_text text keys + values L0–17 ·
  X_rand wrist values L8–17, the change turned by a fixed random rotation per layer (same per-token size, random
  direction; patch_hooks "rotate") · X_wrong wrist values L8–17 from a donor with another task's instruction (an
  object of the same scene that is neither the target nor the partner) · a_all every prefix position (reference).
  base: no twin, no patch. ceil_a / ceil_b: no twin, no patch, the donor's scene in the physics (partner parked at
  PARK / placed at b_xy): what each donor's scene itself gives on S, the ceiling of a full transplant.
Harm on R (twin = the OOD scene: partner drawn back at its PRO place): h_base · h_aKV agentview K+V L8–17 ·
  h_text text K+V L0–17 · h_wV wrist V L8–17.
Every patched job also logs the cosine of the donor's vs the episode's own wrist values L8–17 per call (log_cos), and
every job the target's / partner's pixels in both cameras per call (SC_VIS, 128×128).

  python phase45_pro_twin.py scenes --gpu 7
  python phase45_pro_twin.py bplace --gpu 7
  python phase45_pro_twin.py run --stage sel,hsel --slots 6:2,7:2
  python phase45_pro_twin.py run --stage hsel2 --slots 6:3
  python phase45_pro_twin.py sets
  python phase45_pro_twin.py run --stage suff,harm --slots 6:3,7:3 [--conds a_wV,...]
  python phase45_pro_twin.py summary
T108 (follow-up): run --stage suff --conds a_aKV,b_aKV,a_nw,b_nw · run --stage harm --conds h_aKV_all,h_aKV_lo,h_nw
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
SHORTCUT = HERE.parents[1]
sys.path.insert(0, str(SHORTCUT))

OUT = Path(os.environ.get("T107_OUT", "/outputs/VLA-MI/circuit_tracing/phase45_pro_twin"))
CKPT = "openpi:pi05_libero"
N_ACT = 5
SUITE = "libero_object"
MASK_EPS = Path("/outputs/VLA-activation-masking-train/kvmask/guide/pro/runs/psg-base/jobs/psg-PP-O/episodes.jsonl")
SEL_SEED, EVAL_SEED = 17, 27
PARK = (0.0, 0.9)  # m, world xy: 0 pixels in both cameras (twin and physics checked, T107)
N_PER_TASK = 15
N_HARM_PER_TASK = 25
HSEL_INITS = list(range(25))
HSEL2_INITS = list(range(25, 50))
L8 = list(range(8, 18))
L0_7 = list(range(8))
# T108 (VLA-eval follow-up of Exp (1), 2026-12-28): the non-wrist counterparts of X_wKV, a separate Holm family
T108_SUFF = ("a_aKV", "b_aKV", "a_nw", "b_nw")
T108_HARM = ("h_aKV_all", "h_aKV_lo", "h_nw")
ALL_L = list(range(18))
VIS_HW = (128, 128)
MIN_FREE_MIB = 12000
LAUNCH_HOLD = 90
MAX_TRIES = 3
PY = sys.executable


# ---------------------------------------------------------------- scenes
def pro_files() -> dict[int, dict[str, str]]:
    """task → the PRO bddl / init file the PSG-protocol PP-O runs used (from their episode records)."""
    out = {}
    for line in MASK_EPS.read_text().splitlines():
        r = json.loads(line)
        f = r["init_file"]
        out[r["task_id"]] = {"init": f, "bddl": f.replace("/init_files/", "/bddl_files/").replace(".pruned_init", ".bddl"),
                             "instr": r["instruction"], "target": r["reach_target"][0]}
    return out


def scenes(a: argparse.Namespace) -> None:
    """Settled object xy (root body of each free joint) of every task × init 0–49, original LIBERO-Object init vs the
    PRO init; target / partner / training place per task; the wrong-task instruction per task."""
    os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu), MUJOCO_GL="egl", MUJOCO_EGL_DEVICE_ID=str(a.gpu))
    import run_eval as re_
    from common import episode_seed
    from variants.generate import load_init_states

    lib = re_.libero()
    suite = lib.get_suite(SUITE)
    files = pro_files()
    res: dict[str, Any] = {}
    for t in range(10):
        pos: dict[str, dict] = {}
        for kind in ("orig", "pro"):
            env = lib.LiberoEnv(suite, t, SUITE, obs_type="pixels_agent_pos", observation_height=256,
                                observation_width=256, control_mode="relative", episode_length=280)
            if kind == "pro":
                env._task_bddl_file = files[t]["bddl"]
                env._init_states = load_init_states(files[t]["init"])
            env._ensure_env()
            pos[kind] = {}
            for i in range(50):
                s = episode_seed(7, 0, t, i)
                np.random.seed(s % 2**32)
                env.init_state_id = i
                env.reset(seed=s)
                m, d = re_.inner(env).sim.model, re_.inner(env).sim.data
                e = re_.inner(env)
                pos[kind][i] = {n: d.xpos[m.body_rootid[m.jnt_bodyid[m.joint_name2id(f"{n}_joint0")]]][:2].round(5).tolist()
                                for n in e.objects_dict}
            env.close()
        names = sorted(pos["orig"][0])
        mean = {k: {n: np.mean([pos[k][i][n] for i in range(50)], axis=0) for n in names} for k in pos}
        moved = [n for n in names if np.linalg.norm(mean["orig"][n] - mean["pro"][n]) > 0.03]
        tgt = files[t]["target"]
        assert tgt in moved and len(moved) == 2, (t, moved)
        partner = next(n for n in moved if n != tgt)
        swap_err = float(max(np.linalg.norm(np.subtract(pos["pro"][i][tgt], pos["orig"][i][partner])) for i in range(50)))
        other_err = float(max(np.linalg.norm(np.subtract(pos["pro"][i][n], pos["orig"][i][n]))
                              for i in range(50) for n in names if n not in moved))
        res[str(t)] = {**files[t], "partner": partner, "objects": names, "swap_err_m": round(swap_err, 4),
                       "other_max_shift_m": round(other_err, 4),
                       "train_xy": mean["orig"][tgt].round(4).tolist(), "new_xy": mean["pro"][tgt].round(4).tolist(),
                       "orig": {str(i): pos["orig"][i] for i in range(50)}, "pro": {str(i): pos["pro"][i] for i in range(50)}}
        print(f"task {t}: target {tgt} partner {partner} train {res[str(t)]['train_xy']} new {res[str(t)]['new_xy']} "
              f"swap err {swap_err * 100:.2f} cm, other objects ≤ {other_err * 100:.2f} cm", flush=True)
    langs = {t: suite.tasks[t].language for t in range(10)}
    tgts = {t: files[t]["target"] for t in range(10)}
    for t in range(10):  # wrong task: the next task (cyclic) whose target is in this scene, not the target / partner
        r = res[str(t)]
        cand = [u for u in [(t + k) % 10 for k in range(1, 10)] if tgts[u] in r["objects"] and tgts[u] not in (r["target"], r["partner"])]
        r["wrong_task"] = cand[0]
        r["wrong_instr"] = langs[cand[0]]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "scenes.json").write_text(json.dumps(res, indent=1))
    print("wrote", OUT / "scenes.json")


B_MIN_GAP = 0.10  # m, (b) spot: centre distance to every object and to the empty training place, over all inits
B_BASKET_GAP = 0.15
B_VIS_MIN = 0.5  # agentview pixels of the partner at the spot / at its PRO place
B_WRIST_MIN = 0.3  # wrist pixels at the spot / at its PRO place (init 0): the wrist view also keeps the object
B_X, B_Y = (-0.25, 0.20), (-0.30, 0.15)  # m, the region LIBERO-Object puts objects in (slots ± ~5 cm)


def bplace(a: argparse.Namespace) -> None:
    """Donor (b) spot per task: on a 2.5 cm grid over B_X × B_Y (where LIBERO-Object puts objects), the point whose
    smallest distance to the other objects (target included, basket with B_BASKET_GAP) and to the empty training
    place — over every init of the PRO scene — is largest, among the points where the partner, drawn there by the
    twin at init 0, keeps ≥ B_VIS_MIN of its agentview pixels and ≥ B_WRIST_MIN of its wrist pixels at its PRO place
    (so both views still show the object). Written into scenes.json as b_xy (+ b_gap_m, b_vis)."""
    os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu), MUJOCO_GL="egl", MUJOCO_EGL_DEVICE_ID=str(a.gpu))
    import run_eval as re_
    from common import episode_seed
    from variants.generate import load_init_states

    scs = json.loads((OUT / "scenes.json").read_text())
    lib = re_.libero()
    suite = lib.get_suite(SUITE)
    xs, ys = np.arange(B_X[0], B_X[1] + 1e-6, 0.025), np.arange(B_Y[0], B_Y[1] + 1e-6, 0.025)
    for t in range(10):
        sc = scs[str(t)]
        p, tgt = sc["partner"], sc["target"]
        gaps = []
        for x in xs:
            for y in ys:
                g = 9.9
                for i in range(50):
                    row = sc["pro"][str(i)]
                    for n in sc["objects"]:
                        if n == p:
                            continue
                        d = float(np.hypot(x - row[n][0], y - row[n][1]))
                        g = min(g, d - (B_BASKET_GAP - B_MIN_GAP) if n.startswith("basket") else d)
                    g = min(g, float(np.hypot(x - sc["train_xy"][0], y - sc["train_xy"][1])))
                gaps.append((g, float(x), float(y)))
        gaps.sort(reverse=True)
        mk = []
        for _ in range(2):
            env = lib.LiberoEnv(suite, t, SUITE, obs_type="pixels_agent_pos", observation_height=256, observation_width=256,
                                control_mode="relative", episode_length=280)
            env._task_bddl_file = sc["bddl"]
            env._init_states = load_init_states(sc["init"])
            mk.append(env)
        env, tw = mk
        re_._TWIN.clear()
        re_._TWIN.update(env=tw, cams=["cam1", "cam2"])
        re_.install_render_capture(env)
        s = episode_seed(7, 0, t, 0)
        for e in (env, tw):
            np.random.seed(s % 2**32)
            e.init_state_id = 0
            e.reset(seed=s)
        obs, *_ = env.step(np.zeros(7))
        geoms = re_._subtree_geoms(tw._env.sim, p)
        cams = ("agentview", "robot0_eye_in_hand")

        def pix(xy: list[float] | None) -> dict[str, int]:
            re_._TWIN["place"] = [] if xy is None else [[p, *xy]]
            _, segs = re_.twin_render(obs, seg_cams=cams)
            return {c: int(((segs[c][..., 0] == 5) & np.isin(segs[c][..., 1], geoms)).sum()) for c in cams}

        ref = pix(None)
        pick = None
        for g, x, y in gaps:
            if g < B_MIN_GAP:
                break
            v = pix([x, y])
            if (v["agentview"] >= B_VIS_MIN * ref["agentview"]
                    and v["robot0_eye_in_hand"] >= B_WRIST_MIN * ref["robot0_eye_in_hand"]):
                pick = (g, x, y, v)
                break
        assert pick is not None, f"task {t}: no (b) spot"
        sc["b_xy"] = [round(pick[1], 3), round(pick[2], 3)]
        sc["b_gap_m"] = round(pick[0], 4)
        sc["b_vis"] = {"spot": pick[3], "pro_place": ref}
        for e in (env, tw):
            e.close()
        print(f"task {t}: partner {p} → b_xy {sc['b_xy']} (min gap {pick[0] * 100:.1f} cm; agentview px "
              f"{pick[3]['agentview']} vs {ref['agentview']} at its PRO place, wrist {pick[3]['robot0_eye_in_hand']})",
              flush=True)
    re_._TWIN.clear()
    (OUT / "scenes.json").write_text(json.dumps(scs, indent=1))


# ---------------------------------------------------------------- conditions
def kv(region: str, layers: list[int], part: str = "kv", **extra: Any) -> dict:
    return {"layers": layers, "region": region, "part": part, **extra}


LOG_W = kv("cam2", L8, "v", apply=False, log_cos=True, log_name="wristV")


def patch(instr: str, kvs: list[dict], src_instr: str | None = None) -> dict:
    if not any(k.get("log_name") == "wristV" for k in kvs):
        kvs = [*kvs, LOG_W]
    return {"source_map": {instr: src_instr or instr}, "src_images": ["cam1", "cam2"], "when": {"ever_closed": False},
            "kv": kvs}


def suff_conds(sc: dict) -> dict[str, tuple[str | None, dict | None]]:
    """{condition: (donor "a" / "b" / None, patch spec / None)} on the failure set S."""
    instr = sc["instr"]
    wv = kv("cam2", L8, "v", log_cos=True, log_name="wristV")
    out: dict[str, tuple[str | None, dict | None]] = {"base": (None, None)}
    for x in ("a", "b"):
        out[f"{x}_wV"] = (x, patch(instr, [wv]))
        out[f"{x}_wK"] = (x, patch(instr, [kv("cam2", L8, "k")]))
        out[f"{x}_wKV"] = (x, patch(instr, [kv("cam2", ALL_L, "kv")]))
        out[f"{x}_aV"] = (x, patch(instr, [kv("cam1", L8, "v")]))
        out[f"{x}_text"] = (x, patch(instr, [kv("text", ALL_L, "kv")]))
        out[f"{x}_rand"] = (x, patch(instr, [kv("cam2", L8, "v", rotate=107)]))
        out[f"{x}_wrong"] = (x, patch(instr, [kv("cam2", L8, "v")], src_instr=sc["wrong_instr"]))
    out["a_all"] = ("a", patch(instr, [kv("all", ALL_L, "kv")]))
    for x in ("a", "b"):  # T108: agentview K+V L0-17 · agentview + text K+V L0-17 (= every prefix position but the wrist)
        out[f"{x}_aKV"] = (x, patch(instr, [kv("cam1", ALL_L, "kv")]))
        out[f"{x}_nw"] = (x, patch(instr, [kv("cam1", ALL_L, "kv"), kv("text", ALL_L, "kv")]))
    out["ceil_a"] = (None, None)  # physics = donor (a)'s scene (jobs_for: CEIL_MOVE)
    out["ceil_b"] = (None, None)  # physics = donor (b)'s scene
    return out


CEIL_MOVE = {"ceil_a": "park", "ceil_b": "b"}


def harm_conds(sc: dict) -> dict[str, tuple[str | None, dict | None]]:
    instr = sc["instr"]
    return {"h_base": (None, None),
            "h_aKV": ("ood", patch(instr, [kv("cam1", L8, "kv")])),
            "h_text": ("ood", patch(instr, [kv("text", ALL_L, "kv")])),
            "h_wV": ("ood", patch(instr, [kv("cam2", L8, "v", log_cos=True, log_name="wristV")])),
            # T108: agentview K+V L0-17 · L0-7 · agentview + text K+V L0-17 (every prefix position but the wrist)
            "h_aKV_all": ("ood", patch(instr, [kv("cam1", ALL_L, "kv")])),
            "h_aKV_lo": ("ood", patch(instr, [kv("cam1", L0_7, "kv")])),
            "h_nw": ("ood", patch(instr, [kv("cam1", ALL_L, "kv"), kv("text", ALL_L, "kv")]))}


def twin_spec(donor: str, sc: dict, inits: list[int]) -> dict:
    p = sc["partner"]
    if donor == "a":
        return {"place": [[p, *PARK]], "cams": ["cam1", "cam2"]}
    if donor == "b":  # the partner drawn at the task's empty visible spot (bplace), away from the training place
        return {"place": [[p, *sc["b_xy"]]], "cams": ["cam1", "cam2"]}
    if donor == "ood":  # harm: the partner drawn back at its PRO place (the recipient has it parked)
        return {"place_by_init": {str(i): [[p, *sc["pro"][str(i)][p]]] for i in inits}, "cams": ["cam1", "cam2"]}
    raise ValueError(donor)


def job_env(sc: dict, move: str | None, donor: str | None, spec: dict | None, inits: list[int]) -> dict[str, str]:
    env = {"SC_SCENE": json.dumps({"bddl": sc["bddl"], "init": sc["init"]}),
           "SC_VIS": json.dumps({"objs": [sc["target"], sc["partner"]], "cams": ["robot0_eye_in_hand", "agentview"],
                                 "hw": list(VIS_HW)})}
    if move == "park":
        env["SC_MOVE"] = json.dumps({"place": [[sc["partner"], *PARK]]})
    elif move == "b":
        env["SC_MOVE"] = json.dumps({"place": [[sc["partner"], *sc["b_xy"]]]})
    else:
        assert move is None, move
    if donor is not None:
        env["SC_TWIN"] = json.dumps(twin_spec(donor, sc, inits))
    if spec is not None:
        env["SC_PATCH"] = json.dumps(spec)
    return env


def jobs_for(stage: str, conds: str = "") -> list[dict]:
    scs = json.loads((OUT / "scenes.json").read_text())
    want = set(conds.split(",")) if conds else None
    jobs = []
    if stage in ("sel", "hsel"):
        for t in range(10):
            sc = scs[str(t)]
            inits = list(range(50)) if stage == "sel" else HSEL_INITS
            cond = "base_s17" if stage == "sel" else "park_s17"
            jobs.append(dict(stage=stage, cond=cond, task=t, inits=inits, seed=SEL_SEED,
                             env=job_env(sc, "park" if stage == "hsel" else None, None, None, inits),
                             jd=OUT / "sel" / cond / f"t{t}"))
        return jobs
    if stage == "hsel2":
        for t in range(10):
            sc = scs[str(t)]
            park = episodes(OUT / "sel" / "park_s17" / f"t{t}")
            assert len(park) == len(HSEL_INITS), (t, len(park))
            if any(r["success_orig"] and fc_class(r, sc) == "target" for r in park):
                jobs.append(dict(stage=stage, cond="park_s17", task=t, inits=HSEL2_INITS, seed=SEL_SEED,
                                 env=job_env(sc, "park", None, None, HSEL2_INITS), jd=OUT / "sel" / "park_s17_2" / f"t{t}"))
        return jobs
    sets = json.loads((OUT / "sets.json").read_text())
    for t in range(10):
        sc = scs[str(t)]
        if stage == "suff":
            inits, conds_t, move = sets["S"].get(str(t), []), suff_conds(sc), None
        else:
            inits, conds_t, move = sets["R"].get(str(t), []), harm_conds(sc), "park"
        if not inits:
            continue
        for c, (donor, spec) in conds_t.items():
            if want is not None and c not in want:
                continue
            jobs.append(dict(stage=stage, cond=c, task=t, inits=inits, seed=EVAL_SEED,
                             env=job_env(sc, CEIL_MOVE.get(c, move), donor, spec, inits), jd=OUT / stage / c / f"t{t}"))
    return jobs


# ---------------------------------------------------------------- runner
def episodes(jd: Path) -> list[dict]:
    f = jd / "episodes.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


def done(job: dict) -> bool:
    return {r["init_idx"] for r in episodes(job["jd"])} >= set(job["inits"])


def gpu_free_mib(gpu: int) -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", str(gpu)],
                         capture_output=True, text=True, env=dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID"))
    return int(out.stdout.strip())


def run(a: argparse.Namespace) -> None:
    """run_eval jobs (one per condition × task, the task's inits in one process) on --slots; a launch waits for
    MIN_FREE_MIB free on its GPU and LAUNCH_HOLD s after the previous launch there; a failed job is retried."""
    import queue
    import threading

    jobs = [j for s in a.stage.split(",") for j in jobs_for(s, a.conds) if not done(j)]
    slots = [int(g) for part in a.slots.split(",") for g in [part.split(":")[0]] * int(part.split(":")[1])]
    assert not set(slots) & {0, 2, 3}, "GPUs 0, 2, 3 are other people's"
    print(f"{len(jobs)} jobs ({sum(len(j['inits']) for j in jobs)} episodes) on slots {slots} "
          f"({time.strftime('%m-%d %H:%M')})", flush=True)
    q: queue.Queue = queue.Queue()
    for j in jobs:
        q.put(j)
    base = dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4", CUDA_DEVICE_ORDER="PCI_BUS_ID", MUJOCO_GL="egl",
                PYTHONPATH=str(SHORTCUT.parents[1] / "src"))
    for k in ("SC_MOVE", "SC_TWIN", "SC_PATCH", "SC_SCENE", "SC_VIS", "SC_TWIN_DUMP", "T106_RE_DIR"):
        base.pop(k, None)
    launch = {g: threading.Lock() for g in set(slots)}

    def worker(gpu: int) -> None:
        while True:
            try:
                job = q.get_nowait()
            except queue.Empty:
                return
            jd = job["jd"]
            jd.mkdir(parents=True, exist_ok=True)
            (jd / "job.json").write_text(json.dumps({k: (str(v) if k == "jd" else v) for k, v in job.items()}, indent=1))
            env = dict(base, CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_EGL_DEVICE_ID=str(gpu), **job["env"])
            if "SC_PATCH" in job["env"]:
                env["SC_PATCH_LOG"] = str(jd / "patch_log.json")
            cmd = [PY, str(SHORTCUT / "run_eval.py"), "--policy", "pi05", "--suite", SUITE, "--condition", "C0",
                   "--instr-set", str(SHORTCUT / "instructions" / f"{SUITE}.json"), "--tasks", str(job["task"]),
                   "--init-list", ",".join(map(str, job["inits"])), "--seed", str(job["seed"]), "--video", a.video,
                   "--out", str(jd), "--checkpoint", CKPT, "--n-action-steps", str(N_ACT)]
            t0 = time.time()
            with open(jd / "run.log", "a") as f:
                with launch[gpu]:
                    while (free := gpu_free_mib(gpu)) < MIN_FREE_MIB:
                        print(f"[wait-mem] gpu{gpu} free {free} MiB ({job['cond']} t{job['task']})", flush=True)
                        time.sleep(60)
                    proc = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
                    try:
                        proc.wait(timeout=LAUNCH_HOLD)
                    except subprocess.TimeoutExpired:
                        pass
                rc = proc.wait()
            ok = rc == 0 and done(job)
            tries = job.get("tries", 0) + 1
            tag = f"{job['stage']}/{job['cond']} t{job['task']} n{len(job['inits'])} gpu{gpu} {time.time() - t0:.0f}s"
            if not ok and tries < MAX_TRIES:
                print(f"[retry {tries}] {tag} rc={rc}", flush=True)
                time.sleep(120)
                q.put(dict(job, tries=tries))
                continue
            print(f"[{'ok' if ok else 'FAIL'}] {tag} {time.strftime('%m-%d %H:%M:%S')} left~{q.qsize()}", flush=True)

    ts = [threading.Thread(target=worker, args=(g,)) for g in slots]
    for t in ts:
        t.start()
        time.sleep(5)
    for t in ts:
        t.join()


# ---------------------------------------------------------------- selection
def fc_class(r: dict, sc: dict) -> str:
    o = r.get("first_close_object")
    if not o:
        return "none"
    if o == sc["target"]:
        return "target"
    if o == sc["partner"]:
        return "partner"
    return "fixture" if o.startswith("basket") else "other"


def sets(a: argparse.Namespace) -> None:
    scs = json.loads((OUT / "scenes.json").read_text())
    mask = {}
    for line in MASK_EPS.read_text().splitlines():
        r = json.loads(line)
        mask[(r["task_id"], r["init_idx"])] = r
    rng, rng_r = random.Random(107), random.Random(207)  # separate draws: R can grow (hsel2) without moving S
    S, R, info = {}, {}, {}
    tot = {"mask_fail_nontarget": 0, "s17_fail_nontarget": 0, "both": 0, "s17_succ": 0, "s17_reach": 0, "n": 0}
    for t in range(10):
        sc = scs[str(t)]
        s17 = {r["init_idx"]: r for r in episodes(OUT / "sel" / "base_s17" / f"t{t}")}
        assert len(s17) == 50, (t, len(s17))
        m_bad = {i for i in range(50) if (mr := mask[(t, i)]) and not mr["success"] and mr["first_close_object"]
                 and mr["first_close_object"] != sc["target"]}
        s_bad = {i for i, r in s17.items() if (not r["success_orig"]) and fc_class(r, sc) in ("partner", "other", "fixture")}
        both = sorted(m_bad & s_bad)
        S[str(t)] = sorted(rng.sample(both, min(N_PER_TASK, len(both))))
        tot["mask_fail_nontarget"] += len(m_bad)
        tot["s17_fail_nontarget"] += len(s_bad)
        tot["both"] += len(both)
        tot["s17_succ"] += sum(r["success_orig"] for r in s17.values())
        tot["s17_reach"] += sum(fc_class(r, sc) == "target" for r in s17.values())
        tot["n"] += 50
        park = {r["init_idx"]: r for d in ("park_s17", "park_s17_2") for r in episodes(OUT / "sel" / d / f"t{t}")}
        ok = sorted(i for i, r in park.items() if r["success_orig"] and fc_class(r, sc) == "target")
        R[str(t)] = sorted(rng_r.sample(ok, min(N_HARM_PER_TASK, len(ok))))
        info[str(t)] = {"mask_fail_nontarget": len(m_bad), "s17_fail_nontarget": len(s_bad), "both": len(both),
                        "S": len(S[str(t)]), "park_n": len(park), "park_succ_target": len(ok), "R": len(R[str(t)]),
                        "s17_partner_close": sum(fc_class(r, sc) == "partner" for r in s17.values())}
        print(t, info[str(t)], flush=True)
    print("total", tot, "S", sum(map(len, S.values())), "R", sum(map(len, R.values())))
    f = OUT / "sets.json"
    if f.exists() and (OUT / "suff").exists():
        assert json.loads(f.read_text())["S"] == S, "S changed after suff runs started"
    (OUT / "sets.json").write_text(json.dumps({"S": S, "R": R, "per_task": info, "total": tot}, indent=1))


# ---------------------------------------------------------------- summary
def ep_row(r: dict, sc: dict, jd: Path) -> dict:
    row = {"task": r["task_id"], "init": r["init_idx"], "succ": bool(r["success_orig"]), "fc": fc_class(r, sc),
           "fc_t": r.get("first_close_t")}
    row["reach"] = row["fc"] == "target"
    z = np.load(jd / r["steps_file"])
    # where the gripper closed (the class above is only the nearest object, also when the close is on empty table):
    # EE xy at the first close vs the training place (the partner's PRO place) and the target's PRO place
    tc = row["fc_t"]
    if tc:
        e = z["eef_pos"][min(tc, len(z["eef_pos"])) - 1, :2]
        tr = np.array(sc["train_xy"])
        tg = np.array(sc["pro"][str(r["init_idx"])][sc["target"]])
        row["d_train"], row["d_target"] = float(np.linalg.norm(e - tr)), float(np.linalg.norm(e - tg))
        row["train_app"] = row["d_train"] + 0.03 < row["d_target"]  # T106 / masking-session margin
        row["near_train"] = row["d_train"] < 0.05
        row["near_target"] = row["d_target"] < 0.05
    for cam, short in (("robot0_eye_in_hand", "w"), ("agentview", "a")):
        k = f"vis:{sc['target']}@{cam}"
        if k in z.files:
            v = z[k]
            row[f"vis_{short}0"] = int(v[0])  # target pixels at the first call
            row[f"vis_{short}_frac"] = float((v[: max(1, sum(z['vis:t'] < (row['fc_t'] or 10**9)))] > 0).mean())
    if "cos:wristV" in z.files and len(z["cos:wristV"]):
        c = z["cos:wristV"]
        calls = sorted(set(c[:, 0].tolist()))
        per = [float(c[c[:, 0] == s, 2].mean()) for s in calls]
        row["cos_first"], row["cos_mid"], row["cos_last"] = per[0], per[len(per) // 2], per[-1]
    return row


def boot_paired(d: dict[int, list[float]], n: int = 10000, seed: int = 107) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    tasks = sorted(d)
    vals = []
    for _ in range(n):
        tot, cnt = 0.0, 0
        for t in rng.choice(tasks, len(tasks)):
            x = np.asarray(d[t])
            s = x[rng.integers(0, len(x), len(x))]
            tot += s.sum()
            cnt += len(s)
        vals.append(tot / cnt)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def summary(a: argparse.Namespace) -> None:
    import csv
    from math import comb

    scs = json.loads((OUT / "scenes.json").read_text())
    rows = []
    for stage in ("sel", "suff", "harm"):
        for jd in sorted((OUT / stage).glob("*/t*")):
            for r in episodes(jd):
                rows.append({"stage": stage, "cond": jd.parent.name, **ep_row(r, scs[str(r["task_id"])], jd)})
    if not rows:
        print("no episodes yet")
        return
    with open(OUT / "episodes.csv", "w") as fh:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in rows[0], k))
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    mcn = lambda b, c: 1.0 if b + c == 0 else min(1.0, 2 * sum(comb(b + c, i) for i in range(min(b, c) + 1)) / 2 ** (b + c))  # noqa: E731
    out = {}
    for stage, base in (("suff", "base"), ("harm", "h_base")):
        sr = [r for r in rows if r["stage"] == stage]
        by = {}
        for r in sr:
            by.setdefault(r["cond"], {})[(r["task"], r["init"])] = r
        if base not in by:
            continue
        for c, eps in sorted(by.items()):
            keys = sorted(set(eps) & set(by[base]))
            res = {"n": len(keys)}
            for m in ("succ", "reach"):
                x = [eps[k][m] for k in keys]
                y = [by[base][k][m] for k in keys]
                d: dict[int, list[float]] = {}
                for k, xi, yi in zip(keys, x, y):
                    d.setdefault(k[0], []).append(float(xi) - float(yi))
                gain = sum(xi and not yi for xi, yi in zip(x, y))
                loss = sum(yi and not xi for xi, yi in zip(x, y))
                lo, hi = boot_paired(d) if c != base else (0.0, 0.0)
                res[m] = {"rate": 100 * np.mean(x), "base": 100 * np.mean(y), "diff_pp": 100 * (np.mean(x) - np.mean(y)),
                          "ci": [100 * lo, 100 * hi], "gain": gain, "loss": loss, "p": mcn(gain, loss)}
            fcs = [eps[k]["fc"] for k in keys]
            res["fc"] = {f: 100 * fcs.count(f) / len(fcs) for f in ("target", "partner", "other", "fixture", "none")}
            for m in ("train_app", "near_train", "near_target"):
                v = [float(eps[k][m]) for k in keys if eps[k].get(m) is not None]
                vb = [float(by[base][k][m]) for k in keys if eps[k].get(m) is not None and by[base][k].get(m) is not None]
                res[m] = 100 * float(np.mean(v)) if v else None
                res[m + "_base"] = 100 * float(np.mean(vb)) if vb else None
            res["fc_other_at_train"] = (100 * float(np.mean([eps[k].get("near_train", False) for k in keys
                                                             if eps[k]["fc"] == "other"]))
                                        if any(eps[k]["fc"] == "other" for k in keys) else None)
            cos = [eps[k].get("cos_mid") for k in keys if eps[k].get("cos_mid") is not None]
            res["cos_mid"] = float(np.mean(cos)) if cos else None
            out[f"{stage}/{c}"] = res
            print(f"{stage:5s} {c:9s} n={res['n']:3d} succ {res['succ']['rate']:5.1f} ({res['succ']['diff_pp']:+5.1f} "
                  f"[{res['succ']['ci'][0]:+.1f}, {res['succ']['ci'][1]:+.1f}]) reach {res['reach']['rate']:5.1f} "
                  f"({res['reach']['diff_pp']:+5.1f}) partner {res['fc']['partner']:5.1f} other {res['fc']['other']:5.1f} "
                  f"train_app {res['train_app'] if res['train_app'] is not None else float('nan'):5.1f} "
                  f"near_train {res['near_train'] if res['near_train'] is not None else float('nan'):5.1f} "
                  f"near_tgt {res['near_target'] if res['near_target'] is not None else float('nan'):5.1f}"
                  + (f" cos {res['cos_mid']:.3f}" if res["cos_mid"] is not None else ""), flush=True)
    # Holm over the conditions of a stage, per metric (exact McNemar p vs the stage's base); T107's conditions and
    # the T108 follow-up conditions are separate families (T108 was planned after T107's results)
    t108 = set(T108_SUFF) | set(T108_HARM)
    for stage, base in (("suff", "base"), ("harm", "h_base")):
        for fam in ("t107", "t108"):
            for m in ("succ", "reach"):
                ks = sorted((k for k in out if k.startswith(stage + "/") and not k.endswith("/" + base)
                             and (k.split("/")[1] in t108) == (fam == "t108")), key=lambda k: out[k][m]["p"])
                run_max = 0.0
                for i, k in enumerate(ks):
                    run_max = max(run_max, min(1.0, (len(ks) - i) * out[k][m]["p"]))
                    out[k][m]["p_holm"] = run_max
                    out[k][m]["holm_family"] = f"{stage}/{fam} ({len(ks)})"
    # per task (episode counts), the main conditions
    per_task: dict = {}
    for r in rows:
        if r["stage"] in ("suff", "harm"):
            d = per_task.setdefault(f"{r['stage']}/{r['cond']}", {}).setdefault(str(r["task"]), {"n": 0, "succ": 0, "reach": 0,
                                                                                                "near_train": 0})
            d["n"] += 1
            d["succ"] += int(r["succ"])
            d["reach"] += int(r["reach"])
            d["near_train"] += int(bool(r.get("near_train")))
    (OUT / "per_task.json").write_text(json.dumps(per_task, indent=1))
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("scenes")
    p.add_argument("--gpu", type=int, default=7)
    p = sub.add_parser("bplace")
    p.add_argument("--gpu", type=int, default=7)
    p = sub.add_parser("run")
    p.add_argument("--stage", required=True)
    p.add_argument("--conds", default="")
    p.add_argument("--slots", default="6:2,7:2")
    p.add_argument("--video", default="first:1")
    sub.add_parser("sets")
    sub.add_parser("summary")
    a = ap.parse_args()
    {"scenes": scenes, "bplace": bplace, "run": run, "sets": sets, "summary": summary}[a.cmd](a)


if __name__ == "__main__":
    main()
