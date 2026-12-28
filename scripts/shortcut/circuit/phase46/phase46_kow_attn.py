"""T108 (phase46): why does ko_wall (the action expert reads the wrist tokens only) fix LIBERO-PRO Position Object
failures? VLA-eval follow-up of Exp (1) (T107), part (ii): read-weight redistribution. Part (i) (non-wrist KV
coverage) runs as T107 conditions (phase45_pro_twin.py, T108_SUFF / T108_HARM).

Same scenes, sets and pipeline as T107 (official openpi pi05_libero, 5 actions / query, eval seed 27):
  S = T107's failure set (135 ep, 9 tasks; PP-O scene)   R = T107's harm set (83 ep, 6 tasks; partner parked off view)
Conditions (every call, every denoising step, every expert layer):
  base      π0.5
  ko_wall   SC_GUIDE {"keep_only": [cam2, L0-17]}                                 (VLA-eval configs.json, verbatim)
  kow_vg    SC_GUIDE kow_vg_g075 (ko_wall + wrist value guidance γ 0.75 L8-17)    (VLA-eval configs.json, verbatim)
  mm_wall   no removal: the wrist's logits + log(Z_rest / Z_suffix) per head × action row, so the wrist gets the mass
            ko_wall would give it from the same logits; agentview / text / suffix keep their ratios (attn_hooks.py)
Every job logs the expert's attention per call × step × layer (attn_hooks.py: region masses, within-wrist entropy,
mass on the target / partner tokens of each camera from MuJoCo segmentation; run_eval SC_VIS "tok").
The guide hooks are VLA-eval's kvmask/guide_hooks.py + ko_hooks.py at 114d597e, copied verbatim to
scripts/shortcut/kvmask (sha256 checked at run time).

  python phase46_kow_attn.py run --stage S,R [--conds base,ko_wall,kow_vg,mm_wall] --slots 6:3,7:2
  python phase46_kow_attn.py summary
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phase45"))
import phase45_pro_twin as p45  # noqa: E402

SHORTCUT = HERE.parents[1]
OUT = Path(os.environ.get("T108_OUT", "/outputs/VLA-MI/circuit_tracing/phase46_kow_attn"))
EVAL_CFG = Path("/workspace/VLA-eval/scripts/shortcut/kvmask/guide/configs.json")
ALL_L = list(range(18))
GUIDE = {
    "ko_wall": {"keep_only": [{"region": "cam2", "layers": ALL_L}]},
    "kow_vg_g075": {"keep_only": [{"region": "cam2", "layers": ALL_L}],
                    "vguide": {"prefix": [{"rows": "img", "cols": "instr"}], "gamma": 0.75, "region": "cam2",
                               "layers": list(range(8, 18)), "norm": True}},
}
SHA = {"guide_hooks.py": "d94295377c23ae6ba0e575632c8d8bc7dde8bee8562235553ce6af37cbf36987",
       "ko_hooks.py": "a998ca17d7f236acc0983fc4a6e1f956e1eb76518cb2f6a3cdb104f9eab1c677"}
CONDS = {"base": (None, None), "ko_wall": ("ko_wall", None), "kow_vg": ("kow_vg_g075", None),
         "mm_wall": (None, "wall")}
SETS = {"S": None, "R": "park"}  # set: T107 physics move
GROUPS = {"early": range(0, 6), "mid": range(6, 12), "late": range(12, 18), "all": range(18)}
BOOT = ("m_cam2", "renorm_w", "m_cam1", "m_text", "m_suffix", "H_w", "H_wbar", "ts_w", "ps_w", "ts_a", "ps_a",
        "t_w", "t_a", "p_a")  # paired CIs (task → init bootstrap) only for these; the rest: mean and mean difference


def check_sources() -> None:
    cfg = json.loads(EVAL_CFG.read_text())
    for k, v in GUIDE.items():
        assert cfg[k] == v, f"{k} differs from VLA-eval configs.json: {cfg[k]}"
    for f, h in SHA.items():
        got = hashlib.sha256((SHORTCUT / "kvmask" / f).read_bytes()).hexdigest()
        assert got == h, f"kvmask/{f} changed: {got}"


def jobs_for(stage: str, conds: str = "") -> list[dict]:
    scs = json.loads((p45.OUT / "scenes.json").read_text())
    sets = json.loads((p45.OUT / "sets.json").read_text())
    want = set(conds.split(",")) if conds else set(CONDS)
    jobs = []
    for t in range(10):
        sc = scs[str(t)]
        inits = sets[stage].get(str(t), [])
        if not inits:
            continue
        for c, (gkey, mm) in CONDS.items():
            if c not in want:
                continue
            jd = OUT / stage / c / f"t{t}"
            env = p45.job_env(sc, SETS[stage], None, None, inits)
            vis = json.loads(env["SC_VIS"])
            vis["tok"] = True
            env["SC_VIS"] = json.dumps(vis)
            if gkey is not None:
                env["SC_GUIDE"] = json.dumps(GUIDE[gkey])
                env["SC_GUIDE_LOG"] = str(jd / "guide_log.json")
            env["SC_ATTN"] = json.dumps({"log": str(jd / "attn"), "mass_match": mm})
            jobs.append(dict(stage=stage, cond=c, task=t, inits=inits, seed=p45.EVAL_SEED, env=env, jd=jd))
    return jobs


def run(a: argparse.Namespace) -> None:
    check_sources()
    p45.jobs_for = jobs_for  # the T107 runner (memory guard, retries) over these jobs
    p45.run(a)


# ---------------------------------------------------------------- summary
def boot_fast(d: dict[int, list[float]], n: int = 10000, seed: int = 108) -> tuple[float, float]:
    """task → init bootstrap of the pooled mean, same scheme as phase45 boot_paired (tasks drawn with replacement,
    then each drawn task's values with replacement, independently per draw), vectorised over the n replicates."""
    rng = np.random.default_rng(seed)
    tasks = sorted(d)
    T = len(tasks)
    xs = [np.asarray(d[t], dtype=np.float64) for t in tasks]
    ns = np.array([len(x) for x in xs])
    pick = rng.integers(0, T, (n, T))  # (n, T) task index per draw slot
    sums = np.zeros((n, T))
    for ti, x in enumerate(xs):  # resample every task in every slot; keep the slots that drew it
        r = x[rng.integers(0, len(x), (n, T, len(x)))].sum(-1)
        sums = np.where(pick == ti, r, sums)
    vals = sums.sum(1) / ns[pick].sum(1)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def call_feats(z: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
    """Per call: (call, metric) means over the 10 steps and each layer group, plus derived ratios."""
    rec = z["rec"].astype(np.float64)  # (calls, steps, 18, metrics)
    ms = list(z["metrics"])
    pix = z["pix"].astype(np.float64)  # (calls, 4): t_w p_w t_a p_a pixel shares
    out = {}
    for g, Ls in GROUPS.items():
        r = np.nanmean(rec[:, :, list(Ls), :], axis=(1, 2))  # (calls, metrics); NaN = no mass on that camera
        for i, m in enumerate(ms):
            out[f"{m}|{g}"] = r[:, i]
        out[f"m_text|{g}"] = r[:, ms.index("m_instr")] + r[:, ms.index("m_state")] + r[:, ms.index("m_textrest")]
    out["pix_t_w"], out["pix_p_w"], out["pix_t_a"], out["pix_p_a"] = pix.T
    return out


def summary(a: argparse.Namespace) -> None:
    import csv
    from math import comb

    scs = json.loads((p45.OUT / "scenes.json").read_text())
    rows, attn = [], {}
    for stage in SETS:
        for jd in sorted((OUT / stage).glob("*/t*")):
            cond = jd.parent.name
            for r in p45.episodes(jd):
                sc = scs[str(r["task_id"])]
                row = {"set": stage, "cond": cond, **p45.ep_row(r, sc, jd)}
                f = jd / "attn" / f"attn_i{r['init_idx']}.npz"
                if f.exists():
                    z = np.load(f)
                    meta = json.loads(str(z["meta"]))
                    cf = call_feats(z)
                    pre = np.array([not m["ever_closed"] for m in meta])
                    post = np.array([bool(m["ever_grasped"]) for m in meta])
                    first = np.arange(len(meta)) == 0
                    for ph, sel in (("first", first), ("pre", pre), ("post", post)):
                        if sel.any():
                            attn[(stage, cond, row["task"], row["init"], ph)] = {k: float(np.nanmean(v[sel]))
                                                                                 for k, v in cf.items()}
                    row["n_calls"], row["n_pre"] = len(meta), int(pre.sum())
                    if "mm_err|all" in cf:
                        row["mm_err_max"] = float(np.nanmax(z["rec"][..., list(z["metrics"]).index("mm_err")]))
                rows.append(row)
    if not rows:
        print("no episodes yet")
        return
    with open(OUT / "episodes.csv", "w") as fh:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in rows[0], k))
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    mcn = lambda b, c: 1.0 if b + c == 0 else min(1.0, 2 * sum(comb(b + c, i) for i in range(min(b, c) + 1)) / 2 ** (b + c))  # noqa: E731
    out: dict = {"outcome": {}, "attn": {}}
    for stage in SETS:
        by: dict = {}
        for r in rows:
            if r["set"] == stage:
                by.setdefault(r["cond"], {})[(r["task"], r["init"])] = r
        if "base" not in by:
            continue
        for c, eps in by.items():
            keys = sorted(set(eps) & set(by["base"]))
            res: dict = {"n": len(keys)}
            for m in ("succ", "reach"):
                x = [eps[k][m] for k in keys]
                y = [by["base"][k][m] for k in keys]
                d: dict[int, list[float]] = {}
                for k, xi, yi in zip(keys, x, y):
                    d.setdefault(k[0], []).append(float(xi) - float(yi))
                g = sum(xi and not yi for xi, yi in zip(x, y))
                lo_ = sum(yi and not xi for xi, yi in zip(x, y))
                lo, hi = p45.boot_paired(d, seed=108) if c != "base" else (0.0, 0.0)
                res[m] = {"rate": 100 * np.mean(x), "diff_pp": 100 * (np.mean(x) - np.mean(y)),
                          "ci": [100 * lo, 100 * hi], "gain": g, "loss": lo_, "p": mcn(g, lo_)}
            fcs = [eps[k]["fc"] for k in keys]
            res["fc"] = {f: 100 * fcs.count(f) / len(fcs) for f in ("target", "partner", "other", "fixture", "none")}
            ta = [float(eps[k]["train_app"]) for k in keys if eps[k].get("train_app") is not None]
            res["train_app"] = 100 * float(np.mean(ta)) if ta else None
            sr = [float(eps[k]["succ"]) for k in keys if eps[k]["reach"]]  # success | first close = target
            res["succ_given_reach"] = {"rate": 100 * float(np.mean(sr)) if sr else None, "n": len(sr)}
            out["outcome"][f"{stage}/{c}"] = res
            print(f"{stage} {c:8s} n={res['n']:3d} succ {res['succ']['rate']:5.1f} ({res['succ']['diff_pp']:+5.1f} "
                  f"[{res['succ']['ci'][0]:+.1f}, {res['succ']['ci'][1]:+.1f}] p {res['succ']['p']:.2g}) reach "
                  f"{res['reach']['rate']:5.1f} ({res['reach']['diff_pp']:+5.1f} p {res['reach']['p']:.2g}) "
                  f"partner {res['fc']['partner']:5.1f}", flush=True)
    # mm_wall vs ko_wall directly (paired), and the share of ko_wall's gain that mm_wall recovers
    for stage in SETS:
        by = {}
        for r in rows:
            if r["set"] == stage:
                by.setdefault(r["cond"], {})[(r["task"], r["init"])] = r
        if not all(c in by for c in ("base", "ko_wall", "mm_wall")):
            continue
        keys = sorted(set(by["base"]) & set(by["ko_wall"]) & set(by["mm_wall"]))
        res = {"n": len(keys)}
        for m in ("succ", "reach"):
            x = [float(by["mm_wall"][k][m]) for k in keys]
            y = [float(by["ko_wall"][k][m]) for k in keys]
            b0 = [float(by["base"][k][m]) for k in keys]
            d: dict[int, list[float]] = {}
            for k, xi, yi in zip(keys, x, y):
                d.setdefault(k[0], []).append(xi - yi)
            g = sum(bool(xi) and not yi for xi, yi in zip(x, y))
            lo_ = sum(bool(yi) and not xi for xi, yi in zip(x, y))
            gain_ko, gain_mm = np.mean(y) - np.mean(b0), np.mean(x) - np.mean(b0)
            # share of ko_wall's gain recovered, task → init bootstrap of the ratio of mean gains
            rng = np.random.default_rng(108)
            tasks = sorted({k[0] for k in keys})
            per = {t: [i for i, k in enumerate(keys) if k[0] == t] for t in tasks}
            xs, ys, bs = np.array(x), np.array(y), np.array(b0)
            rat = []
            for _ in range(10000):
                idx = np.concatenate([rng.choice(per[t], len(per[t])) for t in rng.choice(tasks, len(tasks))])
                gk = ys[idx].mean() - bs[idx].mean()
                if gk > 0:
                    rat.append((xs[idx].mean() - bs[idx].mean()) / gk)
            res[m] = {"mm_minus_ko_pp": 100 * float(np.mean(x) - np.mean(y)), "ci": [100 * v for v in p45.boot_paired(d, seed=108)],
                      "gain": g, "loss": lo_, "p": mcn(g, lo_), "recovered": float(gain_mm / gain_ko) if gain_ko > 0 else None,
                      "recovered_ci": [float(np.percentile(rat, 2.5)), float(np.percentile(rat, 97.5))] if rat else None}
        out["outcome"][f"{stage}/mm_vs_ko"] = res
        print(stage, "mm_wall − ko_wall", {m: (round(res[m]["mm_minus_ko_pp"], 1), [round(v, 1) for v in res[m]["ci"]],
                                             f"p {res[m]['p']:.2g}", f"recovered {res[m]['recovered']}")
                                         for m in ("succ", "reach")}, flush=True)
    # attention: per (set, cond, phase) episode means; differences vs base paired by (task, init), task → init bootstrap
    feats = sorted({k for v in attn.values() for k in v})
    for stage in SETS:
        for ph in ("first", "pre", "post"):
            base = {(t, i): v for (s, c, t, i, p), v in attn.items() if s == stage and c == "base" and p == ph}
            for cond in CONDS:
                cur = {(t, i): v for (s, c, t, i, p), v in attn.items() if s == stage and c == cond and p == ph}
                if not cur:
                    continue
                res = {"n": len(cur)}
                for f in feats:
                    vals = [v[f] for v in cur.values() if np.isfinite(v.get(f, np.nan))]
                    if not vals:
                        continue
                    e = {"mean": float(np.mean(vals))}
                    keys = sorted(k for k in set(cur) & set(base)
                                  if np.isfinite(cur[k].get(f, np.nan)) and np.isfinite(base[k].get(f, np.nan)))
                    if cond != "base" and keys:
                        d: dict[int, list[float]] = {}
                        for k in keys:
                            d.setdefault(k[0], []).append(cur[k][f] - base[k][f])
                        e["diff"] = float(np.mean([x for v in d.values() for x in v]))
                        e["n_pair"] = len(keys)
                        if f.split("|")[0] in BOOT and not os.environ.get("T108_NOBOOT"):  # interim: no CIs
                            e["ci"] = list(boot_fast(d))
                    res[f] = e
                out["attn"][f"{stage}/{cond}/{ph}"] = res
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    show = ("m_cam2", "renorm_w", "m_cam1", "m_text", "m_suffix", "H_w", "t_w", "t_a", "p_a")
    for key, res in out["attn"].items():
        print(key, " ".join(f"{f}={res[f + '|all']['mean']:.3f}" for f in show if f + "|all" in res), flush=True)


def tables(a: argparse.Namespace) -> None:
    """summary.json → tables.md (outcomes with Holm over the three methods per set × metric, mm_wall vs ko_wall,
    attention by layer group)."""
    s = json.loads((OUT / "summary.json").read_text())
    oc, at = s["outcome"], s["attn"]
    L = []
    meth = ("ko_wall", "kow_vg", "mm_wall")
    for stage in SETS:
        for m in ("succ", "reach"):
            ks = sorted(meth, key=lambda c: oc[f"{stage}/{c}"][m]["p"])
            run = 0.0
            for i, c in enumerate(ks):
                run = max(run, min(1.0, (len(ks) - i) * oc[f"{stage}/{c}"][m]["p"]))
                oc[f"{stage}/{c}"][m]["p_holm"] = run
    L.append("## 결과 (성공 · reach; 차이 = base 대비 paired, [95 % CI], Holm p 는 세 방법 안에서)\n")
    L.append("| 집합 | 조건 | n | 성공 % (차이 [CI], Holm p) | reach % (차이 [CI], Holm p) | 첫 close partner % | 학습 위치 쪽 % | 성공 \\| 첫 close = target |")
    L.append("|---|---|---|---|---|---|---|---|")
    for stage in SETS:
        for c in CONDS:
            r = oc[f"{stage}/{c}"]
            cell = lambda m: (f"{r[m]['rate']:.1f}" if c == "base" else  # noqa: E731
                              f"{r[m]['rate']:.1f} ({r[m]['diff_pp']:+.1f} [{r[m]['ci'][0]:+.1f}, {r[m]['ci'][1]:+.1f}], {r[m]['p_holm']:.1g})")
            sg = r["succ_given_reach"]
            sgs = "—" if sg["rate"] is None else f"{sg['rate']:.1f} (n {sg['n']})"
            ta = "—" if r["train_app"] is None else f"{r['train_app']:.1f}"
            L.append(f"| {stage} | {c} | {r['n']} | {cell('succ')} | {cell('reach')} | {r['fc']['partner']:.1f} | "
                     f"{ta} | {sgs} |")
    L.append("\n## mm_wall − ko_wall (paired) 과 ko_wall 이득 중 mm_wall 이 회복한 몫\n")
    L.append("| 집합 | 지표 | mm − ko pp [CI] | McNemar p (mm만 / ko만) | 회복 몫 [CI] |")
    L.append("|---|---|---|---|---|")
    for stage in SETS:
        r = oc.get(f"{stage}/mm_vs_ko")
        if not r:
            continue
        for m in ("succ", "reach"):
            x = r[m]
            rc = "—" if x["recovered"] is None else (f"{x['recovered']:.2f}" + (
                f" [{x['recovered_ci'][0]:.2f}, {x['recovered_ci'][1]:.2f}]" if x["recovered_ci"] else ""))
            L.append(f"| {stage} | {m} | {x['mm_minus_ko_pp']:+.1f} [{x['ci'][0]:+.1f}, {x['ci'][1]:+.1f}] | "
                     f"{x['p']:.2g} ({x['gain']} / {x['loss']}) | {rc} |")
    def g(key: str, f: str) -> str:
        e = at.get(key, {}).get(f)
        if e is None or not np.isfinite(e["mean"]):
            return "—"
        out = f"{e['mean']:.3f}"
        if "diff" in e and "ci" in e:
            out += f" ({e['diff']:+.3f} [{e['ci'][0]:+.3f}, {e['ci'][1]:+.3f}])"
        return out
    for stage, ph, title in (("S", "first", "S 첫 호출 (모든 조건이 같은 관측 · 같은 noise)"),
                             ("S", "pre", "S 첫 close 전 호출"), ("R", "post", "R 잡은 뒤 호출")):
        L.append(f"\n## attention: {title} (episode 평균의 평균; 괄호 = base 대비 paired 차이 [CI])\n")
        L.append("| 조건 | 층 | 손목 | 손목만 읽을 때 손목 (renorm) | agentview | text | action 토큰 | 손목 안 엔트로피 | 손목 안 target 몫 | target 픽셀 몫 (손목) |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for c in CONDS:
            key = f"{stage}/{c}/{ph}"
            if key not in at:
                continue
            for grp in ("early", "mid", "late", "all"):
                L.append(f"| {c} | {grp} | {g(key, 'm_cam2|' + grp)} | {g(key, 'renorm_w|' + grp)} | {g(key, 'm_cam1|' + grp)} | "
                         f"{g(key, 'm_text|' + grp)} | {g(key, 'm_suffix|' + grp)} | {g(key, 'H_w|' + grp)} | "
                         f"{g(key, 'ts_w|' + grp)} | {g(key, 'pix_t_w')} |")
    L.append("\n## base 실패 (S): 카메라 자기 질량 중 target / partner(= 학습 위치) 토큰 몫 vs 픽셀 몫\n")
    L.append("| 호출 | 층 | agentview target 몫 | agentview partner 몫 | agentview 픽셀 target / partner | 손목 target 몫 | 손목 partner 몫 | 손목 픽셀 target / partner |")
    L.append("|---|---|---|---|---|---|---|---|")
    for ph in ("first", "pre"):
        key = f"S/base/{ph}"
        for grp in ("early", "mid", "late", "all"):
            L.append(f"| {ph} | {grp} | {g(key, 'ts_a|' + grp)} | {g(key, 'ps_a|' + grp)} | {g(key, 'pix_t_a')} / {g(key, 'pix_p_a')} | "
                     f"{g(key, 'ts_w|' + grp)} | {g(key, 'ps_w|' + grp)} | {g(key, 'pix_t_w')} / {g(key, 'pix_p_w')} |")
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--stage", required=True)
    p.add_argument("--conds", default="")
    p.add_argument("--slots", default="6:3,7:2")
    p.add_argument("--video", default="first:1")
    sub.add_parser("summary")
    sub.add_parser("tables")
    a = ap.parse_args()
    {"run": run, "summary": summary, "tables": tables}[a.cmd](a)


if __name__ == "__main__":
    main()
