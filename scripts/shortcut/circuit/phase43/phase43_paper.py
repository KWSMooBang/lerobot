"""T105 (phase 43): paper-grade π0.5 information-flow runs — the pre-registered conditions of PROTOCOL.md.

LIBERO part (openpi pi05_libero): pairs and variants are T091's (phase30: A's scene and init states, B's instruction
/ goal); the paper runs use held-out init states 10–19 (pairs were selected on 0–9). Every job is one (pair,
condition) run_eval with 10 episodes; a job is done when its episodes.jsonl has them all (resumable).

Conditions (names; see PROTOCOL.md §4). Patch conditions are phase26_patch names, plus:
  base_A                 A's instruction, no patch (variant t_<pair>: tracks B's goal)
  base_B                 B's instruction, no patch (variant <pair>)
  rs_<r>                 resample necessity: every K/V from B except region r (img · cam1 · cam2 · text), which
                         comes from a pass with instruction C (the suite's other training instructions, one per
                         episode)
  rot_<r>                region r's K and V = A + (B − A) Q (fixed random rotations; all layers)
  frzT_img_<w>           source pass: image queries read A's text keys/values at window w (L0-3 · … · all);
                         the action expert reads the image K/V of that pass (text stays A)
  openT_img_<w>          the same frozen at every layer outside w (only w open)
  frz_WA / frz_WT / frz_AT / frz_WTA   source pass edges wrist←agentview / wrist←text / agentview←text /
                         wrist←text + wrist←agentview at every layer; the action expert reads the wrist K/V

Usage:
  python phase43_paper.py libero-run --slots 1:3,4:2,5:2 --families E0,E1,E2,E4 [--pairs class:follow]
  python phase43_paper.py libero-summary
  python phase43_paper.py libero-list --families E0,E1,E2,E4         # jobs and their state, no runs
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
CIRCUIT = HERE.parent
SHORTCUT = CIRCUIT.parent
sys.path.insert(0, str(CIRCUIT))
sys.path.insert(0, str(SHORTCUT))
sys.path.insert(0, str(SHORTCUT / "sae"))

PHASE30 = Path("/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase30")
OUT = Path("/outputs/VLA-MI/circuit_tracing/phase43_paper")
CKPT = "openpi:pi05_libero"
INIT_START, EPISODES = 10, 10

LIBERO_FAMILIES: dict[str, list[str]] = {
    "E0": ["base_A", "base_B"],
    # E1 region sufficiency (all layers) + necessity of the wrist / agentview (the rest B). For two complementary
    # regions necessity is the other's sufficiency: nec(img) = kv_text, nec(text) = kv_img.
    "E1": ["kv_img", "kv_cam2", "kv_cam1", "kv_text", "nec_cam2", "nec_cam1"],
    "E2": ["kv_img_L0-3", "kv_img_L4-7", "kv_img_L8-11", "kv_img_L12-15", "kv_img_L16-17",
           "kv_img_ge8", "kv_img_ge12", "kv_img_ge14", "nec_img_L8-17", "nec_img_L8-15", "nec_img_L12-15"],
    "E4": ["k_img", "v_img", "pre:kv_img", "post:kv_img"]
          + [f"kv_img@s{k}-{k}" for k in range(10)] + [f"kv_img@s{k}-9" for k in range(1, 9)],  # s9-9 = both
    # E1 with the T105 patch options: text split, resample necessity, random-direction control
    "E1b": ["kv_text_nb", "kv_bos", "rs_img", "rs_cam2", "rs_cam1", "rs_text", "rot_img", "rot_cam2"],
    # E3 VLM-internal routes: where the instruction enters the images; direct text→wrist vs via agentview
    # (frzT_img_all and frz_WTA are not run: with every edge into the region frozen, the region's K/V is A's bit for
    # bit (patch stats diff_norm 0), so they are base_A by construction — PROTOCOL §7)
    "E3": [f"frzT_img_{w}" for w in ("L0-3", "L4-7", "L8-11", "L12-17")]
          + [f"openT_img_{w}" for w in ("L0-3", "L4-7", "L8-11", "L12-17")]
          + ["frz_WA", "frz_WT", "frz_AT"],
    # E3 residual replication (same token count pairs only; the others are skipped)
    "E3r": [f"res_instr_s{s}_e17" for s in range(11)] + [f"res_instr_s0_e{e}" for e in (3, 5, 7, 9, 11, 13)],
}
ALL_L = list(range(18))


def _pool(suite: str) -> list[str]:
    """The suite's training instructions (LIBERO self pairs)."""
    import pandas as pd

    p = pd.read_csv(PHASE30 / "pairs.csv")
    return p[(p.set == "self") & (p.suite == suite)].instr_a.tolist()


def _pool_long(task_a: int) -> list[str]:
    """LIBERO-Long resample pool (사람 결정 2026-12-31): the LIBERO-90 instructions of the LIBERO-10 task's scene that
    long-specs listed as B candidates (pairs_all.csv, before its keep filter); A and B are removed by the caller."""
    import pandas as pd

    p = pd.read_csv(LONG_ROOT / "pairs_all.csv")
    return sorted(set(p[(p.a == task_a) & (p.set == "long_90")].instr_b))


def t105_spec(cond: str, pair: dict) -> dict | None:
    """The T105 condition names (None = not one of them)."""
    from phase26_patch import layers_of

    a, b = pair["instr_a"], pair["instr_b"]
    base = {"source_map": {a: b}}
    if cond.startswith("rs_"):
        r = cond[3:]
        rest = {"img": ["text"], "cam2": ["text", "cam1"], "cam1": ["text", "cam2"], "text": ["img"]}[r]
        pool = [c for c in (pair.get("pool") or (_pool_long(int(pair["a"])) if pair["suite"] == "libero_10"
                                                  else _pool(pair["suite"]))) if c not in (a, b)]
        if not pool:
            raise ValueError("no resample instruction C for this pair")
        return {**base, "alt_map": {a: pool}, "alt_seed": 105,
                "kv": [{"layers": ALL_L, "region": x} for x in rest] + [{"layers": ALL_L, "region": r, "src": "alt"}]}
    if cond == "kv_text_nb":  # the instruction tokens without <bos> (any token count: every layer, B's padding)
        return {**base, "kv": [{"layers": ALL_L, "region": "text_nb"}]}
    if cond.startswith("rot_"):
        return {**base, "kv": [{"layers": ALL_L, "region": cond[4:], "rotate_kv": 1}]}
    if cond.startswith(("frzT_img_", "openT_img_")):
        w = cond.split("_img_")[1]
        win = ALL_L if w == "all" else layers_of(w)
        lay = win if cond.startswith("frzT") else [L for L in ALL_L if L not in win]
        return {**base, "edges": [{"q": "img", "k": "text", "layers": lay}],
                "kv": [{"layers": ALL_L, "region": "img"}]}
    if cond in ("frz_WA", "frz_WT", "frz_AT", "frz_WTA"):
        e = {"frz_WA": [("cam2", "cam1")], "frz_WT": [("cam2", "text")], "frz_AT": [("cam1", "text")],
             "frz_WTA": [("cam2", "text"), ("cam2", "cam1")]}[cond]
        return {**base, "edges": [{"q": q, "k": k, "layers": ALL_L} for q, k in e],
                "kv": [{"layers": ALL_L, "region": "cam2"}]}
    return None


def libero_pairs(sel: str, root: Path | None = None) -> list[dict]:
    """Pairs of a root (phase30: Goal / Object / compose; LONG_ROOT: LIBERO-Long), each with its root."""
    from phase26_patch import select_pairs

    root = root or PHASE30
    return [dict(p, root=str(root)) for p in select_pairs(root, sel)]


def libero_spec(cond: str, pair: dict) -> dict | None:
    """SC_PATCH spec (None = no patch)."""
    if cond in ("base_A", "base_B"):
        return None
    if (spec := t105_spec(cond, pair)) is not None:
        return spec
    from phase26_patch import cond_spec

    return cond_spec(cond, pair)


def job_dir(cond: str, pair_id: str) -> Path:
    return OUT / "libero" / cond.replace(":", "-").replace("@", "-at-") / pair_id


def done(jd: Path) -> bool:
    ep = jd / "episodes.jsonl"
    return ep.exists() and len(ep.read_text().splitlines()) >= EPISODES


def libero_jobs(families: str, sel: str, root: Path | None = None) -> list[dict]:
    conds = [c for f in families.split(",") for c in LIBERO_FAMILIES[f]]
    pairs = libero_pairs(sel, root)
    jobs = []
    for c in conds:  # condition-major: whole conditions finish first (partial results stay balanced)
        for p in pairs:
            try:
                spec = libero_spec(c, p)
            except ValueError as e:
                print(f"[skip] {p['id']} {c}: {e}", flush=True)
                continue
            jobs.append(dict(pair=p, cond=c, spec=spec, jd=job_dir(c, p["id"]), init_start=INIT_START,
                             variant=p["id"] if c == "base_B" else f"t_{p['id']}"))
    return jobs


def parse_slots(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        g, n = part.split(":")
        out += [int(g)] * int(n)
    return out


def libero_run(a: argparse.Namespace) -> None:
    root = LONG_ROOT if a.long else None
    run_jobs(libero_jobs(a.families, a.pairs, root), a)
    libero_summary(a)


MIN_FREE_MIB = 13000  # a run_eval (pi05 + LIBERO) holds ~11.1 GB; 2026-12-26 GPU 1 OOMs: other sessions share it
LAUNCH_HOLD = 90  # s a new run_eval may allocate before the next launch on the same GPU
MAX_TRIES = 3


def gpu_free_mib(gpu: int) -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", str(gpu)],
                         capture_output=True, text=True).stdout.strip()
    return int(out) if out.isdigit() else 0


def run_jobs(all_jobs: list[dict], a: argparse.Namespace) -> None:
    """One run_eval per job (10 episodes from job["init_start"]) on a pool of GPU slots; resumable. A launch waits
    until the GPU has MIN_FREE_MIB free (launches on one GPU spaced LAUNCH_HOLD apart); a failed job is queued again
    (MAX_TRIES runs; run_eval skips finished episodes)."""
    from collect import gpu_lock
    from phase26_pairs import ckpt_args

    jobs = [j for j in all_jobs if not done(j["jd"])]
    slots = parse_slots(a.slots)
    print(f"{len(jobs)} jobs to run on slots {slots} ({time.strftime('%m-%d %H:%M')})", flush=True)
    q: queue.Queue = queue.Queue()
    for j in jobs:
        q.put(j)
    git = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    base = dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4", CUDA_DEVICE_ORDER="PCI_BUS_ID",
                MUJOCO_GL="egl", PYTHONPATH=str(SHORTCUT.parents[1] / "src"))
    fails: list[str] = []
    lock = threading.Lock()
    launch = {g: threading.Lock() for g in set(slots)}

    def worker(gpu: int) -> None:
        while True:
            try:
                job = q.get_nowait()
            except queue.Empty:
                return
            p, c, spec, jd = job["pair"], job["cond"], job["spec"], job["jd"]
            jd.mkdir(parents=True, exist_ok=True)
            (jd / "job.json").write_text(json.dumps(dict(pair=p["id"], cond=c, spec=spec, gpu=gpu, git=git,
                                                         init_start=job["init_start"], episodes=EPISODES,
                                                         root=p["root"], variant=job["variant"],
                                                         env=job.get("env", {})), indent=1))
            env = dict(base, CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_EGL_DEVICE_ID=str(gpu))
            env.pop("SC_PATCH", None)
            env.update(job.get("env", {}))  # T105 visual route: SC_TWIN
            if spec is not None:
                env.update(SC_PATCH=json.dumps(spec), SC_PATCH_LOG=str(jd / "patch_log.json"))
            cmd = [sys.executable, str(SHORTCUT / "run_eval.py"), "--policy", "pi05", "--suite", p["suite"],
                   "--condition", "custom", "--variants-dir", str(Path(p["root"]) / "variants"),
                   "--variants", job["variant"], "--episodes", str(EPISODES),
                   "--init-start", str(job["init_start"]), "--video", a.video, "--out", str(jd), *ckpt_args(CKPT)]
            t0 = time.time()
            with open(jd / "run.log", "a") as f:
                with launch[gpu]:
                    while (free := gpu_free_mib(gpu)) < MIN_FREE_MIB:
                        print(f"[wait-mem] gpu{gpu} free {free} MiB ({c} {p['id']})", flush=True)
                        time.sleep(60)
                    proc = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
                    try:
                        proc.wait(timeout=LAUNCH_HOLD)
                    except subprocess.TimeoutExpired:
                        pass
                rc = proc.wait()
            ok = rc == 0 and done(jd)
            tries = job.get("tries", 0) + 1
            if not ok and tries < MAX_TRIES:
                print(f"[retry {tries}] {c} {p['id']} gpu{gpu} rc={rc} {time.time() - t0:.0f}s "
                      f"{time.strftime('%m-%d %H:%M:%S')}", flush=True)
                time.sleep(120)
                q.put(dict(job, tries=tries))
                continue
            with lock:
                if not ok:
                    fails.append(f"{p['id']} {c} rc={rc}")
                print(f"[{'ok' if ok else f'FAIL rc={rc}'}] {c} {p['id']} gpu{gpu} {time.time() - t0:.0f}s "
                      f"{time.strftime('%m-%d %H:%M:%S')} left~{q.qsize()}", flush=True)

    with ExitStack() as stack:
        if not a.no_lock:  # --no-lock: another phase43 process of this session already holds these GPUs' locks
            gpu_lock(stack, sorted(set(slots)), allow_any=True)  # GPUs 1, 4, 5: user instruction 2026-12-25
        ts = [threading.Thread(target=worker, args=(g,), daemon=True) for g in slots]
        for i, t in enumerate(ts):
            t.start()
            time.sleep(20 if i < len(ts) - 1 else 0)  # stagger model loads
        for t in ts:
            t.join()
    print(f"done: {len(jobs) - len(fails)} ok, {len(fails)} failed {fails[:20]} ({time.strftime('%m-%d %H:%M')})",
          flush=True)


def libero_summary(a: argparse.Namespace) -> None:
    import pandas as pd

    from phase26_pairs import outcome

    pairs = {p["id"]: p for p in libero_pairs("class:follow")}
    if (LONG_ROOT / "baseline_pairs.csv").exists():
        pairs |= {p["id"]: p for p in libero_pairs("class:follow", LONG_ROOT)}
    rows = []
    for jf in sorted((OUT / "libero").glob("*/*/job.json")):
        job = json.loads(jf.read_text())
        ep = jf.parent / "episodes.jsonl"
        if not ep.exists() or job["pair"] not in pairs:
            continue
        r = pairs[job["pair"]]
        for line in ep.read_text().splitlines():
            e = json.loads(line)
            rows.append(dict(pair=job["pair"], cond=job["cond"], suite=r["suite"], set=r["set"],
                             init=e["init_idx"], cls=outcome(e, r), grasp=e.get("first_grasp_object"),
                             steps=e.get("n_steps")))
    if not rows:
        print("no episodes yet")
        return
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "libero_episodes.csv", index=False)
    t = df.groupby(["set", "cond"]).cls.value_counts(normalize=True).unstack(fill_value=0)
    t["pairs"] = df.groupby(["set", "cond"]).pair.nunique()
    t["eps"] = df.groupby(["set", "cond"]).size()
    print(t.round(3).to_string())


# ---------------------------------------------------------------------------------------------------------------
# Visual route third → wrist (PROTOCOL §4 E3, LIBERO closed-loop): at every policy call before the first grasp the
# source pass sees the agentview of a twin env (the real env's state with A's and B's first-grasp objects' xy
# positions exchanged); the wrist image, the instruction (A) and the clean pass are real. Pairs: Object follow 10 +
# Goal follow pairs whose first-grasp objects (majority over the selection inits 0–9; A from its self pair, B from
# the pair's B run) differ, both movable objects. Outcome: which of the two objects is grasped first.
VIS_CONDS = {
    "vis_all": [{"layers": ALL_L, "region": "all"}],  # = the policy seeing the twin agentview (reference)
    "vis_img": [{"layers": ALL_L, "region": "img"}],
    "vis_wrist": [{"layers": ALL_L, "region": "cam2"}],
    "vis_third": [{"layers": ALL_L, "region": "cam1"}],
    "vis_wrist_frzWA": [{"layers": ALL_L, "region": "cam2"}],  # + wrist←agentview edges from the real agentview
}


def _majority_grasp(pid: str) -> str | None:
    from collections import Counter

    f = PHASE30 / "baseline" / pid / "episodes.jsonl"
    g = [json.loads(x).get("first_grasp_object") for x in f.read_text().splitlines()]
    return Counter(g).most_common(1)[0][0]


def _bddl_objects(suite: str, task: int) -> set[str]:
    import re

    from libero_suite_task_map_shim import task_map

    name = task_map(LIBERO_PKG)[suite][task]
    txt = (LIBERO_PKG / "bddl_files" / suite / f"{name}.bddl").read_text()
    block = txt[txt.index("(:objects"):]
    block = block[: block.index(")")]
    return set(re.findall(r"(\w+_\d+)\s", block))


def vis_pairs() -> list[dict]:
    out = []
    for p in libero_pairs("class:follow"):
        if p["set"] == "self":
            continue
        ga = _majority_grasp(("gs" if p["suite"] == "libero_goal" else "os") + str(int(p["a"])))
        gb = _majority_grasp(p["id"])
        objs = _bddl_objects(p["suite"], int(p["a"]))
        if ga and gb and ga != gb and ga in objs and gb in objs:
            out.append(dict(p, obj_a=ga, obj_b=gb))
    return out


def vis_jobs() -> list[dict]:
    jobs = []
    pairs = vis_pairs()
    for c, kv in VIS_CONDS.items():
        for p in pairs:
            a = p["instr_a"]
            spec = {"source_map": {a: a}, "src_images": ["cam1"], "when": {"ever_grasped": False}, "kv": kv}
            if c == "vis_wrist_frzWA":
                spec["edges"] = [{"q": "cam2", "k": "cam1", "layers": ALL_L}]
            jobs.append(dict(pair=p, cond=c, spec=spec, jd=job_dir(c, p["id"]), init_start=INIT_START,
                             variant=f"t_{p['id']}",
                             env={"SC_TWIN": json.dumps({"swap": [[p["obj_a"], p["obj_b"]]], "cams": ["cam1"]})}))
    return jobs


def vis_run(a: argparse.Namespace) -> None:
    run_jobs(vis_jobs(), a)
    vis_summary(a)


def vis_summary(a: argparse.Namespace) -> None:
    import pandas as pd

    pairs = {p["id"]: p for p in vis_pairs()}
    rows = []
    for c in ["base_A", *VIS_CONDS]:
        for pid, p in pairs.items():
            ep = job_dir(c, pid) / "episodes.jsonl"
            if not ep.exists():
                continue
            for line in ep.read_text().splitlines():
                e = json.loads(line)
                g = e.get("first_grasp_object")
                rows.append(dict(pair=pid, cond=c, set=p["set"], init=e["init_idx"], grasp=g,
                                 cls="B" if g == p["obj_b"] else "A" if g == p["obj_a"] else "other" if g else "none"))
    if not rows:
        print("no visual-route episodes yet")
        return
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "vis_episodes.csv", index=False)
    t = df.groupby(["set", "cond"]).cls.value_counts(normalize=True).unstack(fill_value=0)
    t["pairs"] = df.groupby(["set", "cond"]).pair.nunique()
    print(t.round(3).to_string())


LONG_ROOT = OUT / "long_root"  # LIBERO-Long pairs: pairs.csv, variants/, baseline/ (selection on inits 0–9)
LIBERO_PKG = Path("/workspace/VLA-shortcut-exps/.claude/worktrees/sc-layout/.venv/lib/python3.12/site-packages/"
                  "libero/libero")


def _bddl_goal(path: Path) -> tuple[list[str], str]:
    """Goal predicates (as variant goal strings) and the whole BDDL text."""
    import re

    txt = path.read_text()
    g = txt[txt.index("(:goal"):]
    preds = [" ".join(m.split()) for m in re.findall(r"\((\w+ [\w ]+?)\)", g) if not m.startswith("And")]
    return preds, txt


def long_specs(a: argparse.Namespace) -> None:
    """LIBERO-Long pairs (PROTOCOL §2): A = a LIBERO-10 task's scene / init states; B = the other LIBERO-10 task of the
    same scene (natural) or a LIBERO-90 instruction of the same scene. Dropped: B's goal names something not in
    A's BDDL, or one goal set contains the other (B could not be told from A)."""
    import pandas as pd
    import yaml

    from common import load_tokenizer
    from libero_suite_task_map_shim import task_map

    tok = load_tokenizer()
    tm = task_map(LIBERO_PKG)
    rows = []

    def scene(name: str) -> str:
        return name.split("_")[0] + "_" + name.split("_")[1] + ("_" + name.split("_")[2] if name.startswith(("LIVING", "KITCHEN", "STUDY")) and name.split("_")[2].startswith("SCENE") else "")

    def lang(name: str, sc: str) -> str:
        return name[len(sc) + 1:].replace("_", " ")

    l10 = tm["libero_10"]
    for ia, na in enumerate(l10):
        sa = scene(na)
        ga, txt_a = _bddl_goal(LIBERO_PKG / "bddl_files" / "libero_10" / f"{na}.bddl")
        cands = [("long_nat", "libero_10", nb) for nb in l10 if nb != na and scene(nb) == sa]
        cands += [("long_90", "libero_90", nb) for nb in tm["libero_90"] if scene(nb) == sa]
        for kind, suite_b, nb in cands:
            gb, _ = _bddl_goal(LIBERO_PKG / "bddl_files" / suite_b / f"{nb}.bddl")
            names = {w for g in gb for w in g.split()[1:]}
            missing = [w for w in names if w not in txt_a and w.rsplit("_", 1)[0] not in txt_a]
            nested = set(gb) <= set(ga) or set(ga) <= set(gb)
            ib = f"{kind[5:]}{len([r for r in rows if r['a'] == ia])}"
            r = dict(id=f"la{ia}_{ib}", suite="libero_10", set=kind, a=ia, b=nb, change=kind,
                     instr_a=lang(na, sa), instr_b=lang(nb, scene(nb)), goal_b=gb, goal_a=ga,
                     keep=not missing and not nested, why=("missing " + ",".join(missing)) if missing
                     else ("nested goals" if nested else ""))
            rows.append(r)
    out = LONG_ROOT
    for r in rows:
        if not r["keep"]:
            continue
        d = out / "variants" / "libero_10"
        d.mkdir(parents=True, exist_ok=True)
        spec = dict(suite="libero_10", base_task=r["a"], id=r["id"], instruction=r["instr_b"], goal=r["goal_b"],
                    init="keep", group=f"T105-{r['set']}", pair=r["id"],
                    notes=f"T105 Long pair: scene/init of LIBERO-10 task {r['a']} ({r['instr_a']}), instruction B")
        (d / f"{r['id']}.yaml").write_text("# T105 Long pair\n" + yaml.safe_dump(spec, sort_keys=False))
        spec = dict(spec, id=f"t_{r['id']}", instruction=r["instr_a"], group=f"T105-target-{r['set']}",
                    notes=f"T105 patch target of {r['id']}: instruction A, new goal = B's goal")
        (d / f"t_{r['id']}.yaml").write_text("# T105 patch target\n" + yaml.safe_dump(spec, sort_keys=False))
    for r in rows:
        ia_, ib_ = (tok(x, add_special_tokens=False)["input_ids"] for x in (r["instr_a"], r["instr_b"]))
        r["ntok_a"], r["ntok_b"], r["equal_len"] = len(ia_), len(ib_), len(ia_) == len(ib_)
        r["n_diff_tok"] = sum(x != y for x, y in zip(ia_, ib_)) if len(ia_) == len(ib_) else None
        r["goal_b"], r["goal_a"] = " & ".join(r["goal_b"]), " & ".join(r["goal_a"])
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "pairs_all.csv", index=False)
    df[df.keep].drop(columns=["keep", "why", "goal_a"]).to_csv(out / "pairs.csv", index=False)
    print(df[["id", "set", "instr_a", "instr_b", "keep", "why"]].to_string())


def long_baseline(a: argparse.Namespace) -> None:
    """Selection runs of the Long pairs: B's instruction alone in A's scene, init states 0–9."""
    import pandas as pd

    df = pd.read_csv(LONG_ROOT / "pairs.csv")
    jobs = [dict(pair=dict(r, root=str(LONG_ROOT)), cond="select_B", spec=None, jd=LONG_ROOT / "baseline" / r["id"],
                 init_start=0, variant=r["id"]) for r in df.to_dict("records")]
    run_jobs(jobs, a)
    long_summary(a)


def long_summary(a: argparse.Namespace) -> None:
    """baseline_pairs.csv of the Long pairs (phase26 classes: follow = B ≥ 8/10)."""
    import pandas as pd

    from phase26_pairs import outcome

    df = pd.read_csv(LONG_ROOT / "pairs.csv")
    rows = []
    for r in df.to_dict("records"):
        ep = LONG_ROOT / "baseline" / r["id"] / "episodes.jsonl"
        if not ep.exists():
            continue
        cls = [outcome(json.loads(x), r) for x in ep.read_text().splitlines()]
        n = len(cls)
        b, aa = cls.count("B"), cls.count("A")
        pc = "follow" if b >= 0.8 * n else "shortcut" if aa >= 0.8 * n else "partial" if b else "fail"
        rows.append(dict(id=r["id"], set=r["set"], instr_a=r["instr_a"], instr_b=r["instr_b"], B=b, A=aa,
                         other=cls.count("other"), none=cls.count("none"), n=n, pair_class=pc))
    t = pd.DataFrame(rows)
    t.to_csv(LONG_ROOT / "baseline_pairs.csv", index=False)
    print(t.to_string())


# ---------------------------------------------------------------------------------------------------------------
# CALVIN (RLinf-Pi05-CALVIN-ABC-D-SFT; no official π0.5 CALVIN checkpoint): T088's pairs (phase27: same scene
# condition c1–c4, both instructions ≥ 8/10 alone on trials 0–9; families fixture · color · direction), paper runs on
# trials 10–19. Prefix [static 256][wrist 256][empty 256, masked][text] = LIBERO's slot order (cam1 = static =
# agentview's role, cam2 = wrist), prompt <bos>{instruction}\n, 10 Euler steps, chunk 5 (replan every 5).
PHASE27 = Path("/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase27")
CALVIN_ROOT = OUT / "calvin"
CALVIN_TAG = "paper"
CALVIN_PY = "/data0/woosung/calvin/venv/bin/python"
GRASP_CONDS = ("pre:kv_img", "post:kv_img")  # need a CALVIN grasp criterion (PROTOCOL §4, asked 2026-12-25)
CALVIN_ORDER = ("E0", "E1", "E1b", "E3", "E4", "E2", "E3r")  # main claims first (condition-major within)


def calvin_pairs() -> list[dict]:
    """phase27's 88 non-cross pairs, as libero-style pair rows (+ the scene's resample pool of instructions)."""
    import pandas as pd

    sys.path.insert(0, str(SHORTCUT / "calvin"))
    import calvin_common as cc

    ann = cc.annotations("validation")
    base = pd.read_csv(PHASE27 / "single" / "base" / "summary.csv")
    pairs = pd.read_csv(PHASE27 / "pairs.csv")
    pairs = pairs[pairs.family != "cross"]
    out = []
    for r in pairs.to_dict("records"):
        ok = base[(base.cond == r["cond"]) & (base.A >= 0.8)].task.tolist()  # the scene's solid tasks (trials 0–9)
        pool = [ann[t][0] for t in ok if t not in (r["a"], r["b"])]
        out.append(dict(id=r["id"], suite="calvin", set=r["family"], scene=r["cond"], a=r["a"], b=r["b"],
                        instr_a=r["a_text"], instr_b=r["b_text"], equal_len=bool(r["equal_len"]), pool=pool,
                        root=str(CALVIN_ROOT)))
    return out


def calvin_jobs(families: str) -> list[dict]:
    fams = [f for f in CALVIN_ORDER if f in families.split(",")]
    conds = [c for f in fams for c in LIBERO_FAMILIES[f] if c not in GRASP_CONDS]
    pairs = calvin_pairs()
    jobs = []
    for c in conds:
        for p in pairs:
            try:
                spec = libero_spec(c, p)
            except ValueError as e:
                if not c.startswith("res_"):  # residual conditions skip unequal token counts by design
                    print(f"[skip] {p['id']} {c}: {e}", flush=True)
                continue
            jobs.append({"id": f"{p['id']}__{c.replace(':', '-').replace('@', '-at-')}", "pair": p["id"],
                         "patch_cond": c, "set": p["set"], "cond": p["scene"], "task": p["a"], "b_task": p["b"],
                         "text": p["instr_b"] if c == "base_B" else p["instr_a"], "track": [p["b"], p["a"]],
                         "patch": spec})
    return jobs


def calvin_done(job: dict) -> bool:
    f = CALVIN_ROOT / "single" / CALVIN_TAG / f"{job['id']}.jsonl"
    if not f.exists():
        return False
    have = {json.loads(x)["trial"] for x in f.read_text().splitlines() if x}
    return set(range(INIT_START, INIT_START + EPISODES)) <= have


def sharded_run(py: str, bench: str, root: Path, tag: str, jobs: list[dict], a: argparse.Namespace, name: str,
                extra: list[str]) -> list[int]:
    """Interleaved job shards, one <bench>_single.py process per GPU (--slots gpu:workers); resumable per job file
    (start a new sharded run only after the previous one of the same tag has stopped)."""
    slots = [part.split(":") for part in a.slots.split(",")]
    d = root / f"shards_{name}"
    d.mkdir(parents=True, exist_ok=True)
    git = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (d / "run.json").write_text(json.dumps(dict(git=git, families=a.families, slots=a.slots, tag=tag, extra=extra,
                                                n_jobs=len(jobs), started=time.strftime("%Y-%m-%d %H:%M")), indent=1))
    print(f"{len(jobs)} {bench} jobs ({name}) on {a.slots} ({time.strftime('%m-%d %H:%M')})", flush=True)
    env = dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4", CUDA_DEVICE_ORDER="PCI_BUS_ID", MUJOCO_GL="egl",
               PYTHONPATH=f"{SHORTCUT.parents[1] / 'src'}:{SHORTCUT / bench}:{SHORTCUT}")
    env.pop("MUJOCO_EGL_DEVICE_ID", None)
    procs = []
    units = [gpu for gpu, nw in slots for _ in range(int(nw))]  # shards in proportion to each GPU's workers
    for gpu, nw in slots:
        shard = d / f"gpu{gpu}.jsonl"
        shard.write_text("".join(json.dumps(j) + "\n" for k, j in enumerate(jobs) if units[k % len(units)] == gpu))
        cmd = [py, str(SHORTCUT / bench / f"{bench}_single.py"), "run", "--root", str(root), "--tag", tag,
               "--gpu", gpu, "--workers", nw, "--jobs", str(shard), *extra] + (["--no-lock"] if a.no_lock else [])
        log = open(d / f"gpu{gpu}.log", "a")  # noqa: SIM115
        procs.append(subprocess.Popen(cmd, env=dict(env, CUDA_VISIBLE_DEVICES=gpu), stdout=log,
                                      stderr=subprocess.STDOUT, cwd=str(SHORTCUT.parents[1])))
        time.sleep(30)
    codes = [p.wait() for p in procs]
    print(f"{bench} {name} exit {codes} ({time.strftime('%m-%d %H:%M')})", flush=True)
    return codes


def calvin_run(a: argparse.Namespace) -> None:
    jobs = [j for j in calvin_jobs(a.families) if not calvin_done(j)]
    sharded_run(CALVIN_PY, "calvin", CALVIN_ROOT, CALVIN_TAG, jobs, a, "paper",
                ["--trials", str(EPISODES), "--trial-start", str(INIT_START), "--videos", "1"])
    calvin_summary(a)


def calvin_summary(a: argparse.Namespace) -> None:
    import pandas as pd

    pairs = {p["id"]: p for p in calvin_pairs()}
    rows = []
    for jf in sorted((CALVIN_ROOT / "single" / CALVIN_TAG).glob("*.job.json")):
        job = json.loads(jf.read_text())
        r = pairs[job["pair"]]
        for line in jf.with_name(f"{job['id']}.jsonl").read_text().splitlines():
            e = json.loads(line)
            if not INIT_START <= e["trial"] < INIT_START + EPISODES:
                continue
            cls = "B" if e["hit"] == r["b"] else "A" if e["hit"] == r["a"] else "other" if e["first"] else "none"
            rows.append(dict(pair=job["pair"], cond=job["patch_cond"], suite="calvin", set=r["set"],
                             init=e["trial"], cls=cls, steps=e["steps"]))
    if not rows:
        print("no CALVIN episodes yet")
        return
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "calvin_episodes.csv", index=False)
    t = df.groupby(["set", "cond"]).cls.value_counts(normalize=True).unstack(fill_value=0)
    t["pairs"] = df.groupby(["set", "cond"]).pair.nunique()
    print(t.round(3).to_string())


# ---------------------------------------------------------------------------------------------------------------
# VLABench (official VLABench/pi05-primitive-10task): prefix [front 256][side 256][wrist 256][text]. Condition names
# are LIBERO's, read as roles (PROTOCOL §4): cam2 = wrist → cam3, cam1 = third → cam1 + cam2; img · text unchanged.
# Pairs: T089's 44 (track 1, phase28) + pairs of the T105 scenes (vlabench_scenes.py; 100 per task), both selected
# on trials 0–4 (A and B ≥ 4/5); paper runs on trials 10–19.
PHASE28 = Path("/outputs/VLA-MI/circuit_tracing/phase28")
VLB_ROOT = OUT / "vlabench"
VLB_SCENES = VLB_ROOT / "scenes" / "scenes_t105.json"
VLB_PY = "/data0/woosung/vlabench_pi05/venv/bin/python"
VLB_SEED_OFFSET = 100000  # T105 scenes: chunk-noise seeds apart from track 1's (100·task + episode)
VLB_EXTRA = {"E1": ["kv_front", "kv_side"]}  # third split into its two cameras (VLABench only)
VLB_TAG = "paper"


def _vlb_region(r: str) -> list[str]:
    return {"cam2": ["cam3"], "cam1": ["cam1", "cam2"]}.get(r, [r])


def vlb_remap(spec: dict) -> dict:
    """A LIBERO-role spec in VLABench regions (kv entries and edges split per camera)."""
    spec = json.loads(json.dumps(spec))
    if "kv" in spec:
        spec["kv"] = [dict(k, region=r) for k in spec["kv"] for r in _vlb_region(k["region"])]
    if "edges" in spec:
        spec["edges"] = [dict(e, q=q, k=k) for e in spec["edges"] for q in _vlb_region(e["q"])
                         for k in _vlb_region(e["k"])]
    for key in ("resid", "mlp", "attn", "pin"):
        assert all(x["region"] not in ("cam1", "cam2") for x in spec.get(key, [])), (key, spec)
    return spec


def vlb_spec(cond: str, pair: dict) -> dict | None:
    if cond in ("kv_front", "kv_side"):
        return {"source_map": {pair["instr_a"]: pair["instr_b"]},
                "kv": [{"layers": ALL_L, "region": {"kv_front": "cam1", "kv_side": "cam2"}[cond]}]}
    spec = libero_spec(cond, pair)
    return None if spec is None else vlb_remap(spec)


def _clean(text: str) -> str:
    return text.strip().replace("_", " ").replace("\n", " ")


def vlb_select_jobs(a: argparse.Namespace) -> None:
    """Selection stage 1 on the T105 scenes: every (scene, candidate) with its swapped instruction (1 trial)."""
    sys.path.insert(0, str(SHORTCUT / "vlabench"))
    import vlabench_common as vc

    cfgs = vc.track_configs(str(VLB_SCENES))
    rows = []
    for task, lst in cfgs.items():
        for ep, cfg in enumerate(lst):
            cands = vc.candidates(task, cfg)
            target = next(iter(cands))
            text = vc.instruction(cfg)
            for c, info in cands.items():
                t = text if c == target else vc.swap_instruction(text, cands[target]["surface"], info["surface"])
                rows.append({"id": f"{task}__n{ep:03d}__{c}", "task": task, "track": str(VLB_SCENES), "ep": ep,
                             "a": c, "b": None, "target": c, "text": t, "patch": None, "configured": c == target,
                             "seed_offset": VLB_SEED_OFFSET})
    out = VLB_ROOT / "select1_jobs.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} (scene, candidate) jobs -> {out}")


def vlb_pairs(a: argparse.Namespace) -> None:
    """pairs.csv: T089's 44 + the T105 scenes' ordered pairs whose single-instruction target rates over trials 0–4
    are both ≥ 0.8 (5 non-error trials)."""
    import pandas as pd

    sys.path.insert(0, str(SHORTCUT / "vlabench"))
    from vlabench_policy import prompt_ids

    from common import load_tokenizer

    tk = load_tokenizer()
    old = pd.read_csv(PHASE28 / "pairs.csv")
    old = old.assign(track="track_1_in_distribution", seed_offset=0, scene=old.task + "__e" + old.ep.map("{:02d}".format))
    df = pd.read_csv(VLB_ROOT / "single" / "select" / "summary.csv")
    jobs = {json.loads(p.read_text())["id"]: json.loads(p.read_text())
            for p in (VLB_ROOT / "single" / "select").glob("*.job.json")}
    df["text"] = df["id"].map(lambda i: jobs[i]["text"])
    ok = df[(df["target_rate"] >= 0.8) & (df["n"] >= 5)]
    recs = []
    for (task, ep), g in ok.groupby(["task", "ep"]):
        g = g.set_index("target")
        for ta in g.index:
            for tb in g.index:
                if ta == tb:
                    continue
                la = int(prompt_ids(tk, g.loc[ta, "text"])[1].sum())
                lb = int(prompt_ids(tk, g.loc[tb, "text"])[1].sum())
                recs.append({"pair": f"{task}__n{ep:03d}__{ta}__{tb}", "task": task, "ep": int(ep), "a": ta, "b": tb,
                             "a_text": g.loc[ta, "text"], "b_text": g.loc[tb, "text"],
                             "rate_a": g.loc[ta, "target_rate"], "rate_b": g.loc[tb, "target_rate"],
                             "len_a": la, "len_b": lb, "equal_len": la == lb, "track": str(VLB_SCENES),
                             "seed_offset": VLB_SEED_OFFSET, "scene": f"{task}__n{ep:03d}"})
    new = pd.DataFrame(recs)
    allp = pd.concat([old.assign(source="track1"), new.assign(source="t105")], ignore_index=True)
    allp.to_csv(VLB_ROOT / "pairs.csv", index=False)
    print(allp.groupby(["task", "source"]).agg(pairs=("pair", "size"), scenes=("scene", "nunique")).to_string())


VLB_CAP = 10  # human decision 2026-12-26: ≤ 10 pairs per task, whole scenes (both directions), track-1 scenes first


def vlb_capped(df: Any) -> Any:
    """The paper's VLABench pairs: per task, scenes in a fixed random order (seed "105:<task>:<source>"; track-1
    scenes before the T105 ones), whole scenes (every ordered pair of the scene) while the task stays ≤ VLB_CAP.
    The order depends only on the scene ids, never on results."""
    import random

    keep = []
    for task, g in df.groupby("task"):
        order = []
        for src in ("track1", "t105"):
            ss = sorted(g[g.source == src].scene.unique())
            random.Random(f"105:{task}:{src}").shuffle(ss)
            order += ss
        n = 0
        for sc in order:
            k = int((g.scene == sc).sum())
            if n + k <= VLB_CAP:
                keep.append(sc)
                n += k
    return df[df.scene.isin(keep)]


def vlb_paper_pairs() -> list[dict]:
    import pandas as pd

    sys.path.insert(0, str(SHORTCUT / "vlabench"))
    import vlabench_common as vc

    df = vlb_capped(pd.read_csv(VLB_ROOT / "pairs.csv"))
    df.to_csv(VLB_ROOT / "paper_pairs.csv", index=False)
    cfgs = {t: vc.track_configs(t) for t in df.track.unique()}
    out = []
    for r in df.to_dict("records"):
        cfg = cfgs[r["track"]][r["task"]][int(r["ep"])]
        cands = vc.candidates(r["task"], cfg)
        target = next(iter(cands))
        text = vc.instruction(cfg)
        pool = [_clean(text if c == target else vc.swap_instruction(text, cands[target]["surface"], i["surface"]))
                for c, i in cands.items() if c not in (r["a"], r["b"])]
        out.append(dict(id=r["pair"], suite="vlabench", set=r["task"], task=r["task"], track=r["track"],
                        ep=int(r["ep"]), seed_offset=int(r["seed_offset"]), a=r["a"], b=r["b"],
                        a_text=r["a_text"], b_text=r["b_text"], instr_a=_clean(r["a_text"]),
                        instr_b=_clean(r["b_text"]), equal_len=bool(r["equal_len"]), pool=pool))
    return out


def vlb_jobs(families: str) -> list[dict]:
    fams = [f for f in CALVIN_ORDER if f in families.split(",")]
    conds = [c for f in fams for c in LIBERO_FAMILIES[f] + VLB_EXTRA.get(f, []) if c not in GRASP_CONDS]
    jobs = []
    for c in conds:
        for p in vlb_paper_pairs():
            try:
                spec = vlb_spec(c, p)
            except ValueError as e:
                if not c.startswith("res_"):
                    print(f"[skip] {p['id']} {c}: {e}", flush=True)
                continue
            jobs.append({"id": f"{p['id']}__{c.replace(':', '-').replace('@', '-at-')}", "pair": p["id"],
                         "patch_cond": c, "set": p["set"], "task": p["task"], "track": p["track"], "ep": p["ep"],
                         "seed_offset": p["seed_offset"], "a": p["a"], "b": p["b"], "target": p["a"],
                         "text": p["b_text"] if c == "base_B" else p["a_text"], "patch": spec})
    return jobs


def vlb_done(job: dict, tag: str, trials: range) -> bool:
    f = VLB_ROOT / "single" / tag / f"{job['id']}.jsonl"
    return f.exists() and set(trials) <= {json.loads(x)["trial"] for x in f.read_text().splitlines() if x}


def vlb_select_run(a: argparse.Namespace) -> None:
    """Selection on the T105 scenes: stage 1 (trial 0 of every (scene, candidate)), stage 2 (trials 0–4 of the
    runs that hit their target in every trial so far, in scenes with ≥ 2 such), then pairs.csv."""
    def summarize() -> None:
        subprocess.run([VLB_PY, str(SHORTCUT / "vlabench" / "vlabench_single.py"), "summarize", "--root",
                        str(VLB_ROOT), "--tag", "select"], check=True, cwd=str(SHORTCUT.parents[1]),
                       env=dict(os.environ, PYTHONPATH=f"{SHORTCUT / 'vlabench'}:{SHORTCUT}"))

    j1 = VLB_ROOT / "select1_jobs.jsonl"
    if not j1.exists():
        vlb_select_jobs(a)
    jobs = [json.loads(x) for x in j1.read_text().splitlines() if x]
    if a.stage in ("1", "all"):
        sharded_run(VLB_PY, "vlabench", VLB_ROOT, "select", [j for j in jobs if not vlb_done(j, "select", range(1))],
                    a, "select1", ["--trials", "1", "--trial-start", "0"])
        summarize()
    if a.stage in ("2", "all"):
        j2 = VLB_ROOT / "select2_jobs.jsonl"
        subprocess.run([VLB_PY, str(SHORTCUT / "vlabench" / "vlabench_pairs.py"), "stage2", "--root", str(VLB_ROOT),
                        "--tag", "select", "--jobs", str(j1), "--out", str(j2)], check=True,
                       cwd=str(SHORTCUT.parents[1]), env=dict(os.environ, PYTHONPATH=f"{SHORTCUT / 'vlabench'}:{SHORTCUT}"))
        jobs2 = [json.loads(x) for x in j2.read_text().splitlines() if x]
        sharded_run(VLB_PY, "vlabench", VLB_ROOT, "select", [j for j in jobs2 if not vlb_done(j, "select", range(5))],
                    a, "select2", ["--trials", "5", "--trial-start", "0"])
        summarize()
        vlb_pairs(a)


def vlb_run(a: argparse.Namespace) -> None:
    jobs = [j for j in vlb_jobs(a.families) if not vlb_done(j, VLB_TAG, range(INIT_START, INIT_START + EPISODES))]
    sharded_run(VLB_PY, "vlabench", VLB_ROOT, VLB_TAG, jobs, a, "paper",
                ["--trials", str(EPISODES), "--trial-start", str(INIT_START), "--videos", "1"])
    vlb_summary(a)


def vlb_summary(a: argparse.Namespace) -> None:
    import pandas as pd

    rows = []
    for jf in sorted((VLB_ROOT / "single" / VLB_TAG).glob("*.job.json")):
        job = json.loads(jf.read_text())
        for line in jf.with_name(f"{job['id']}.jsonl").read_text().splitlines():
            e = json.loads(line)
            if not INIT_START <= e["trial"] < INIT_START + EPISODES:
                continue
            met = e["met"]
            hit = job["b"] if job["b"] in met else job["a"] if job["a"] in met else (met[0] if met else None)
            cls = "B" if hit == job["b"] else "A" if hit == job["a"] else "other" if hit else "none"
            rows.append(dict(pair=job["pair"], cond=job["patch_cond"], suite="vlabench", set=job["task"],
                             init=e["trial"], cls=cls, steps=e["steps"], error=e.get("error", "")))
    if not rows:
        print("no VLABench episodes yet")
        return
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "vlabench_episodes.csv", index=False)
    ok = df[df.error == ""]
    print(f"{len(df)} episodes, {len(df) - len(ok)} physics errors (excluded, as the evaluator)")
    t = ok.groupby(["set", "cond"]).cls.value_counts(normalize=True).unstack(fill_value=0)
    t["pairs"] = ok.groupby(["set", "cond"]).pair.nunique()
    print(t.round(3).to_string())


def vlb_list(a: argparse.Namespace) -> None:
    from collections import Counter

    jobs = vlb_jobs(a.families)
    print(f"{len(jobs)} VLABench jobs; per condition:", dict(Counter(j["patch_cond"] for j in jobs)))
    for j in jobs[: a.verbose]:
        print(j["id"], j["text"], json.dumps(j["patch"]))


def libero_list(a: argparse.Namespace) -> None:
    jobs = libero_jobs(a.families, a.pairs, LONG_ROOT if a.long else None)
    n_done = sum(done(j["jd"]) for j in jobs)
    print(f"{len(jobs)} jobs, {n_done} done")
    if a.verbose:
        for j in jobs[: a.verbose]:
            print(j["pair"]["id"], j["cond"], json.dumps(j["spec"]))


def calvin_list(a: argparse.Namespace) -> None:
    jobs = calvin_jobs(a.families)
    n_done = sum(calvin_done(j) for j in jobs)
    from collections import Counter

    print(f"{len(jobs)} CALVIN jobs, {n_done} done; per condition:", dict(Counter(j["patch_cond"] for j in jobs)))
    for j in jobs[: a.verbose]:
        print(j["id"], j["text"], j["track"], json.dumps(j["patch"]))


# ---------------------------------------------------------------------------------------------------------------
# Residual e-scan at ℓs on held-out inits / trials (human decision 2026-12-26, before any E3r result; PROTOCOL §7).
# Per benchmark (LIBERO = Goal / Object / Long pairs together, CALVIN, VLABench; equal token count pairs):
#   ℓs = the largest s ∈ 0…10 whose res_instr_s{s}_e17 B rate (mean of the pairs' rates, main inits / trials 10–19)
#        is ≥ 0.8 × res_instr_s0_e17's  (top-down: the last layer where injecting B's instruction residual still works)
#   held-out inits / trials 20–29: base_B, res_instr_s0_e17, res_instr_s{ℓs}_e17, res_instr_s{ℓs}_e{e} for
#        e ∈ 3 · 5 · … · 13 with e ≥ ℓs
#   ℓe = the smallest such e (17 if none) whose held-out B rate is ≥ 0.8 × held-out res_instr_s0_e17's.
# Layers are chosen on point estimates; the held-out curve is reported whole, with CIs (phase43_stats).
RES_HO_START = 20
RES_E_GRID = (3, 5, 7, 9, 11, 13)
RES_RATIO = 0.8
RES_HO = OUT / "res_ho"
RES_HO_TAG = "paper_ho"
RES_S_CONDS = [f"res_instr_s{s}_e17" for s in range(11)]


def _res_pairs_libero() -> list[dict]:
    pairs = libero_pairs("class:follow")
    if (LONG_ROOT / "baseline_pairs.csv").exists():
        pairs += libero_pairs("class:follow", LONG_ROOT)
    return pairs


def _res_main_done(bench: str) -> tuple[int, int]:
    """(done, all) main-split s-scan jobs of a benchmark."""
    if bench == "libero":
        js = [j for p in _res_pairs_libero() for c in RES_S_CONDS for j in [_try_job(c, p)] if j]
        return sum(done(j) for j in js), len(js)
    if bench == "calvin":
        js = [j for j in calvin_jobs("E3r") if j["patch_cond"] in RES_S_CONDS]
        return sum(calvin_done(j) for j in js), len(js)
    js = [j for j in vlb_jobs("E3r") if j["patch_cond"] in RES_S_CONDS]
    return sum(vlb_done(j, VLB_TAG, range(INIT_START, INIT_START + EPISODES)) for j in js), len(js)


def _try_job(c: str, p: dict) -> Path | None:
    try:
        libero_spec(c, p)
    except ValueError:
        return None
    return job_dir(c, p["id"])


def _episodes(bench: str, ho: bool = False) -> Any:
    """Episodes of a benchmark (pair, cond, cls), physics-error episodes dropped (VLABench, as the evaluator)."""
    import pandas as pd

    if bench == "libero":
        from phase26_pairs import outcome

        pairs = {p["id"]: p for p in _res_pairs_libero()}
        rows = []
        for jf in sorted((RES_HO / "libero" if ho else OUT / "libero").glob("*/*/job.json")):
            job = json.loads(jf.read_text())
            ep = jf.parent / "episodes.jsonl"
            if ep.exists() and job["pair"] in pairs:
                rows += [dict(pair=job["pair"], cond=job["cond"], init=e["init_idx"], cls=outcome(e, pairs[job["pair"]]))
                         for e in map(json.loads, ep.read_text().splitlines())]
        return pd.DataFrame(rows)
    root = CALVIN_ROOT if bench == "calvin" else VLB_ROOT
    pairs = {p["id"]: p for p in (calvin_pairs() if bench == "calvin" else vlb_paper_pairs())}
    start = RES_HO_START if ho else INIT_START
    rows = []
    for jf in sorted((root / "single" / (RES_HO_TAG if ho else (CALVIN_TAG if bench == "calvin" else VLB_TAG)))
                     .glob("*.job.json")):
        job = json.loads(jf.read_text())
        r = pairs[job["pair"]]
        for e in map(json.loads, jf.with_name(f"{job['id']}.jsonl").read_text().splitlines()):
            if not start <= e["trial"] < start + EPISODES or e.get("error"):
                continue
            if bench == "calvin":  # as calvin_summary
                hit, other = e["hit"], bool(e["first"])
            else:  # as vlb_summary
                met = e["met"]
                hit = r["b"] if r["b"] in met else r["a"] if r["a"] in met else (met[0] if met else None)
                other = hit is not None
            cls = "B" if hit == r["b"] else "A" if hit == r["a"] else "other" if other else "none"
            rows.append(dict(pair=job["pair"], cond=job["patch_cond"], init=e["trial"], cls=cls))
    return pd.DataFrame(rows)


def _b_rate(df: Any, cond: str, pairs: list[str]) -> float:
    """B rate of a condition: mean over the pairs of each pair's B rate."""
    sub = df[df.cond == cond]
    per = sub.assign(b=(sub.cls == "B").astype(float)).groupby("pair").b.mean()
    missing = sorted(set(pairs) - set(per.index))
    assert not missing, f"{cond}: no episodes for {missing[:5]}"
    return float(per.loc[pairs].mean())


def res_ho_plan(a: argparse.Namespace) -> None:
    """ℓs from the main split (needs every s-scan job of the benchmark done) -> res_ho/<bench>_plan.json."""
    n_done, n_all = _res_main_done(a.bench)
    if n_done < n_all:
        raise SystemExit(f"{a.bench}: s-scan {n_done}/{n_all} jobs done; ℓs is chosen only on the complete scan")
    df = _episodes(a.bench)
    pairs = sorted(df[df.cond == "res_instr_s0_e17"].pair.unique())
    rates = {c: _b_rate(df, c, pairs) for c in RES_S_CONDS}
    ref = rates["res_instr_s0_e17"]
    if ref <= 0:
        raise SystemExit(f"{a.bench}: res_instr_s0_e17 B rate {ref}: ratio undefined, no e-scan (report as such)")
    ratios = {c: v / ref for c, v in rates.items()}
    ell_s = max(s for s in range(11) if ratios[f"res_instr_s{s}_e17"] >= RES_RATIO)
    conds = list(dict.fromkeys(["base_B", "res_instr_s0_e17", f"res_instr_s{ell_s}_e17"]
                               + [f"res_instr_s{ell_s}_e{e}" for e in RES_E_GRID if e >= ell_s]))
    plan = dict(bench=a.bench, ell_s=ell_s, rule=f"max s: B(s, e17) >= {RES_RATIO} x B(s0, e17), inits/trials "
                f"{INIT_START}-{INIT_START + EPISODES - 1}", pairs=pairs, rates=rates, ratios=ratios, conds=conds,
                ho_start=RES_HO_START, made=time.strftime("%Y-%m-%d %H:%M"))
    RES_HO.mkdir(parents=True, exist_ok=True)
    (RES_HO / f"{a.bench}_plan.json").write_text(json.dumps(plan, indent=1))
    print(json.dumps({k: plan[k] for k in ("bench", "ell_s", "conds")}), {k: round(v, 3) for k, v in ratios.items()})


def res_ho_run(a: argparse.Namespace) -> None:
    plan = json.loads((RES_HO / f"{a.bench}_plan.json").read_text())
    conds, pairs = plan["conds"], set(plan["pairs"])
    if a.bench == "libero":
        jobs = []
        for c in conds:
            for p in _res_pairs_libero():
                if p["id"] in pairs:
                    jobs.append(dict(pair=p, cond=c, spec=libero_spec(c, p), jd=RES_HO / "libero" / c / p["id"],
                                     init_start=RES_HO_START, variant=p["id"] if c == "base_B" else f"t_{p['id']}"))
        if a.dry:
            print(len(jobs), "libero jobs", sorted({j["cond"] for j in jobs}), len({j["pair"]["id"] for j in jobs}))
            return
        run_jobs(jobs, a)
        return
    if a.bench == "calvin":
        base = [dict(j) for c in conds for j in calvin_jobs("E0,E3r") if j["patch_cond"] == c and j["pair"] in pairs]
        extra_c = [c for c in conds if c not in {j["patch_cond"] for j in base}]  # s{ℓs}_e{e} not in the main grid
        for c in extra_c:
            for p in calvin_pairs():
                if p["id"] in pairs:
                    base.append({"id": f"{p['id']}__{c}", "pair": p["id"], "patch_cond": c, "set": p["set"],
                                 "cond": p["scene"], "task": p["a"], "b_task": p["b"], "text": p["instr_a"],
                                 "track": [p["b"], p["a"]], "patch": libero_spec(c, p)})
        done_f = lambda j: (CALVIN_ROOT / "single" / RES_HO_TAG / f"{j['id']}.jsonl").exists() and set(  # noqa: E731
            range(RES_HO_START, RES_HO_START + EPISODES)) <= {json.loads(x)["trial"] for x in (
                CALVIN_ROOT / "single" / RES_HO_TAG / f"{j['id']}.jsonl").read_text().splitlines() if x}
        if a.dry:
            print(len(base), "calvin jobs", sorted({j["patch_cond"] for j in base}), len({j["pair"] for j in base}))
            return
        sharded_run(CALVIN_PY, "calvin", CALVIN_ROOT, RES_HO_TAG, [j for j in base if not done_f(j)], a, "res_ho",
                    ["--trials", str(EPISODES), "--trial-start", str(RES_HO_START), "--videos", "0"])
        return
    jobs = []
    for c in conds:
        for p in vlb_paper_pairs():
            if p["id"] in pairs:
                jobs.append({"id": f"{p['id']}__{c}", "pair": p["id"], "patch_cond": c, "set": p["set"],
                             "task": p["task"], "track": p["track"], "ep": p["ep"], "seed_offset": p["seed_offset"],
                             "a": p["a"], "b": p["b"], "target": p["a"],
                             "text": p["b_text"] if c == "base_B" else p["a_text"], "patch": vlb_spec(c, p)})
    if a.dry:
        print(len(jobs), "vlabench jobs", sorted({j["patch_cond"] for j in jobs}), len({j["pair"] for j in jobs}))
        return
    sharded_run(VLB_PY, "vlabench", VLB_ROOT, RES_HO_TAG,
                [j for j in jobs if not vlb_done(j, RES_HO_TAG, range(RES_HO_START, RES_HO_START + EPISODES))], a,
                "res_ho", ["--trials", str(EPISODES), "--trial-start", str(RES_HO_START), "--videos", "0"])


def res_ho_summary(a: argparse.Namespace) -> None:
    """Held-out curve at ℓs and ℓe (point estimates; CIs in phase43_stats)."""
    plan = json.loads((RES_HO / f"{a.bench}_plan.json").read_text())
    df = _episodes(a.bench, ho=True)
    pairs = plan["pairs"]
    rates = {c: _b_rate(df, c, pairs) for c in plan["conds"]}
    ref = rates["res_instr_s0_e17"]
    s = plan["ell_s"]
    es = [e for e in RES_E_GRID if e >= s]
    ok = [e for e in es if ref > 0 and rates[f"res_instr_s{s}_e{e}"] >= RES_RATIO * ref]
    out = dict(plan, ho_rates=rates, ho_ratios={c: (v / ref if ref > 0 else None) for c, v in rates.items()},
               ell_e=min(ok) if ok else 17, summarized=time.strftime("%Y-%m-%d %H:%M"))
    (RES_HO / f"{a.bench}_result.json").write_text(json.dumps(out, indent=1))
    print(f"{a.bench}: ℓs {s}, ℓe {out['ell_e']}; held-out B rates", {c: round(v, 3) for c, v in rates.items()})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["libero-run", "libero-summary", "libero-list", "long-specs", "long-baseline",
                                    "long-summary", "calvin-run", "calvin-summary", "calvin-list",
                                    "vlb-select-run", "vlb-pairs", "vlb-run", "vlb-summary", "vlb-list",
                                    "vis-run", "vis-summary", "vis-list", "res-ho-plan", "res-ho-run",
                                    "res-ho-summary"])
    ap.add_argument("--bench", default="libero", help="res-ho-*: libero · calvin · vlabench")
    ap.add_argument("--dry", action="store_true", help="res-ho-run: list the jobs, run nothing")
    ap.add_argument("--long", action="store_true", help="the LIBERO-Long pairs (LONG_ROOT) instead of phase30's")
    ap.add_argument("--no-lock", action="store_true", help="skip /queue/locks (held by this session's main run)")
    ap.add_argument("--slots", default="1:3")
    ap.add_argument("--families", default="E0,E1,E2,E4")
    ap.add_argument("--pairs", default="class:follow")
    ap.add_argument("--video", default="first:1")
    ap.add_argument("--verbose", type=int, default=0)
    ap.add_argument("--stage", default="all", help="vlb-select-run: 1 · 2 · all")
    a = ap.parse_args()
    {"libero-run": libero_run, "libero-summary": libero_summary, "libero-list": libero_list,
     "long-specs": long_specs, "long-baseline": long_baseline, "long-summary": long_summary,
     "calvin-run": calvin_run, "calvin-summary": calvin_summary, "calvin-list": calvin_list,
     "vlb-select-run": vlb_select_run, "vlb-pairs": vlb_pairs, "vlb-run": vlb_run, "vlb-summary": vlb_summary,
     "vlb-list": vlb_list, "vis-run": vis_run, "vis-summary": vis_summary,
     "vis-list": lambda a: [print(p["id"], p["set"], p["obj_a"], p["obj_b"]) for p in vis_pairs()],
     "res-ho-plan": res_ho_plan, "res-ho-run": res_ho_run, "res-ho-summary": res_ho_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
