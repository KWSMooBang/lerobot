"""Circuit tracing T087 (stage 26), steps 3–4: closed-loop activation patching over task pairs.

The policy runs in A's scene with A's instruction (patch-target variant t_<pair>: new goal = B's goal, original goal =
A's, every training goal tracked); at every policy call the prefix is also run with B's instruction (patch_hooks
source_map) and the chosen activations are taken from it. Outcome per episode: B (B's goal) > A (A's goal) > other
(another training goal) > none.

Condition names (B = source, A = the given instruction):
  kv_<r>                 keys+values the action expert reads at region r, every VLM layer
                         r ∈ cam1 (agentview) · cam2 (wrist) · img · text · word · instr · all
  kv_<r>_L<a>-<b>        layers a..b only;  kv_<r>_ge<l> / kv_<r>_le<l>: layers ≥ l / ≤ l
  k_<r>[...] / v_<r>[...]  keys only / values only (same layer suffixes)
  nec_<r>_L<a>-<b>       every key/value from B except region r (an image region) at layers a..b (uniqueness)
  res_<r>_s<s>_e<e>      residual: B's at region r entering VLM layer s, A's again entering layer e+1 (e = 17:
                         kept), the action expert's text keys/values pinned to A;  resnp_…: without the pin
  attn_<r>[_L<a>-<b>]    item 5: B's VLM self-attention output (after o_proj) at image region r, at every layer
                         (or a..b), the action expert's text keys/values pinned to A;  mlp_<r>…: B's MLP output;
                         attnnp_… / mlpnp_…: without the pin
  <cond>@s<a>-<b>        the action expert reads the patched cache only at denoising steps a..b
  pre:<cond> / post:<cond>  patch only at calls where nothing / something is held
word / instr / res need a B of the same token count; text with another count goes over every layer only.

Usage:
  python phase26_patch.py run --root <phase26> --tag <run> --gpu 2 --pairs class:follow --conds kv_cam1,kv_cam2
  python phase26_patch.py summarize --root <phase26> --tag <run>
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "sae"))

ALL = list(range(18))
IMG = ("cam1", "cam2", "img")


def layers_of(suffix: str) -> list[int]:
    if not suffix:
        return ALL
    if m := re.fullmatch(r"L(\d+)-(\d+)", suffix):
        return list(range(int(m[1]), int(m[2]) + 1))
    if m := re.fullmatch(r"L(\d+)", suffix):
        return [int(m[1])]
    if m := re.fullmatch(r"ge(\d+)", suffix):
        return list(range(int(m[1]), 18))
    if m := re.fullmatch(r"le(\d+)", suffix):
        return list(range(int(m[1]) + 1))
    raise ValueError(f"layer suffix {suffix!r}")


def cond_spec(cond: str, pair: dict) -> dict:
    """SC_PATCH spec of a condition name for a pair row (instr_a, instr_b, equal_len)."""
    spec: dict = {"source_map": {pair["instr_a"]: pair["instr_b"]}}
    if ":" in cond:
        when, cond = cond.split(":", 1)
        spec["when"] = {"grasped": {"pre": False, "post": True}[when]}
    if "@" in cond:
        cond, st = cond.split("@")
        a, b = re.fullmatch(r"s(\d+)-(\d+)", st).groups()
        spec["kv_steps"] = list(range(int(a), int(b) + 1))
    eq = bool(pair["equal_len"])
    head, _, rest = cond.partition("_")
    if head in ("kv", "k", "v"):
        region, _, suf = rest.partition("_")
        if region in ("word", "instr") and not eq:
            raise ValueError(f"{cond}: needs a B of the same token count")
        if region in ("text", "all") and not eq and layers_of(suf) != ALL:
            raise ValueError(f"{cond}: B of another token count — text only over every layer")
        e = {"layers": layers_of(suf), "region": region}
        if head != "kv":
            e["part"] = head
        spec["kv"] = [e]
    elif head == "nec":
        region, _, suf = rest.partition("_")
        assert region in IMG, "nec: the kept path must be an image region"
        W = layers_of(suf)
        others = {"cam1": ["cam2"], "cam2": ["cam1"], "img": []}[region]
        kv = [{"layers": ALL, "region": "text"}] + [{"layers": ALL, "region": r} for r in others]
        if rest_l := [L for L in ALL if L not in W]:
            kv.append({"layers": rest_l, "region": region})
        spec["kv"] = kv
    elif head in ("res", "resnp"):
        m = re.fullmatch(r"(\w+?)_s(\d+)_e(\d+)", rest)
        region, s, e = m[1], int(m[2]), int(m[3])
        if not eq:
            raise ValueError(f"{cond}: needs a B of the same token count")
        spec["resid"] = [{"layer": s, "region": region}]
        if e + 1 < 18:
            spec["resid"].append({"layer": e + 1, "region": region, "from": "target"})
        if head == "res":
            spec["pin"] = [{"region": "text", "layers": ALL}]
    elif head in ("attn", "mlp", "attnnp", "mlpnp"):
        region, _, suf = rest.partition("_")
        if region not in IMG:
            raise ValueError(f"{cond}: attn / mlp patches at an image region only")
        part = head[:-2] if head.endswith("np") else head
        spec[part] = [{"layer": L, "region": region} for L in layers_of(suf)]
        if not head.endswith("np"):
            spec["pin"] = [{"region": "text", "layers": ALL}]
    else:
        raise ValueError(f"unknown condition {cond!r}")
    return spec


def select_pairs(root: Path, sel: str) -> list[dict]:
    import pandas as pd

    pairs = pd.read_csv(root / "pairs.csv").set_index("id")
    if sel.startswith("class:"):
        bp = pd.read_csv(root / "baseline_pairs.csv").set_index("id")
        keep = [i for i in bp.index if bp.loc[i, "pair_class"] in sel[6:].split("+")]
    else:
        keep = sel.split(",")
    return [dict(pairs.loc[i], id=i) for i in keep]


def run(a: argparse.Namespace) -> None:
    from collect import gpu_lock
    from phase26_pairs import ckpt_args

    root = Path(a.root)
    out = root / "patch" / a.tag
    jobs = []
    for p in select_pairs(root, a.pairs):
        for c in a.conds.split(","):
            try:
                jobs.append((p, c, cond_spec(c, p)))
            except ValueError as e:
                print(f"[skip] {p['id']} {c}: {e}", flush=True)
    print(f"{len(jobs)} jobs", flush=True)
    base = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), MUJOCO_EGL_DEVICE_ID=str(a.gpu))
    base.setdefault("OMP_NUM_THREADS", "4")  # torch CPU pool defaults to 112 spinning threads per run_eval

    def one(job: tuple) -> None:
        p, c, spec = job
        jd = out / p["id"] / c.replace(":", "-").replace("@", "-at-")
        ep = jd / "episodes.jsonl"
        if ep.exists() and len(ep.read_text().splitlines()) >= a.episodes:
            return
        jd.mkdir(parents=True, exist_ok=True)
        (jd / "job.json").write_text(json.dumps(dict(pair=p["id"], cond=c, spec=spec), indent=1))
        env = dict(base, SC_PATCH=json.dumps(spec), SC_PATCH_LOG=str(jd / "patch_log.json"))
        cmd = [sys.executable, str(HERE.parent / "run_eval.py"), "--policy", "pi05", "--suite", p["suite"],
               "--condition", "custom", "--variants-dir", str(root / "variants"), "--variants", f"t_{p['id']}",
               "--episodes", str(a.episodes), "--video", a.video, "--out", str(jd), *ckpt_args(a.checkpoint)]
        t0 = time.time()
        with open(jd / "run.log", "a") as f:
            rc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=False).returncode
        tag = "ok" if rc == 0 else f"FAIL rc={rc}"
        print(f"[{tag}] {p['id']} {c} gpu{a.gpu} {time.time() - t0:.0f}s {time.strftime('%H:%M:%S')}", flush=True)

    with ExitStack() as stack:
        gpu_lock(stack, [a.gpu], allow_any=True)  # GPU 2: explicit instruction for this task
        with ThreadPoolExecutor(a.jobs) as pool:
            list(pool.map(one, jobs))
    summarize(a)


def summarize(a: argparse.Namespace) -> None:
    import pandas as pd

    from phase26_pairs import outcome

    root = Path(a.root)
    out = root / "patch" / a.tag
    pairs = pd.read_csv(root / "pairs.csv").set_index("id")
    rows = []
    for jf in sorted(out.glob("*/*/job.json")):
        job = json.loads(jf.read_text())
        ep = jf.parent / "episodes.jsonl"
        if not ep.exists():
            continue
        r = dict(pairs.loc[job["pair"]], id=job["pair"])
        for line in ep.read_text().splitlines():
            e = json.loads(line)
            rows.append(dict(pair=job["pair"], cond=job["cond"], suite=r["suite"], set=r["set"], change=r["change"],
                             init=e["init_idx"], cls=outcome(e, r), grasp=e.get("first_grasp_object")))
    if not rows:
        print("no episodes yet")
        return
    df = pd.DataFrame(rows)
    df.to_csv(out / "episodes.csv", index=False)
    t = df.groupby(["pair", "cond"]).cls.value_counts().unstack(fill_value=0)
    for c in ("B", "A", "other", "none"):
        if c not in t:
            t[c] = 0
    t["n"] = t[["B", "A", "other", "none"]].sum(axis=1)
    bp = root / "baseline_pairs.csv"
    if bp.exists():
        b = pd.read_csv(bp).set_index("id")
        t["B_instr"] = [b.loc[p, "B"] / b.loc[p, "n"] if p in b.index else None for p, _ in t.index]
        t["effect"] = (t.B / t.n) / t.B_instr  # share of the B-instruction effect
    t.to_csv(out / "by_pair_cond.csv")
    print(t.to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "summarize", "specs"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--tag", default="run1")
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--pairs", default="class:follow")
    ap.add_argument("--conds", default="kv_cam1,kv_cam2,kv_img,kv_text,kv_word,kv_instr")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--video", default="first:1")
    ap.add_argument("--checkpoint", default=None, help="T090: e.g. openpi:pi05_libero (default: pi05lib)")
    a = ap.parse_args()
    if a.cmd == "specs":  # print the specs (dry run)
        for p in select_pairs(Path(a.root), a.pairs):
            for c in a.conds.split(","):
                try:
                    print(p["id"], c, json.dumps(cond_spec(c, p)))
                except ValueError as e:
                    print(p["id"], c, "SKIP", e)
        return
    {"run": run, "summarize": summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
