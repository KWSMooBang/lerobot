"""T109 closed-loop: the expert heads chosen by the top-k stage, on held-out init states (PROTOCOL, human decisions
2026-12-31 11:00 and 12:40, before any closed-loop result).

Site E's smallest k whose top-k heads reach 0.8 × the layer-level reference (open-loop, Goal train) was k = 2: expert
layer 14, query heads 1 and 0 (libero_topk/topk_rank.json). Closed-loop, openpi pi05_libero, the T105 LIBERO follow
pairs (106), held-out init states 20–29 (screen frames came from 0–4, top-k from 5–9, T105's paper runs from 10–19),
10 episodes per (pair, condition). Conditions (patch_hooks SC_PATCH; text K/V always A's, as T105's kv_img):
  base_A, base_B   no patch (instruction A / B)
  kv_img           every expert layer reads B's image K/V
  sE_L14           only expert layer 14 reads B's image K/V (all 8 query heads; the layer-level reference)
  sE_top2          only heads 1 · 0 of layer 14 read B's image K/V (patch_hooks "expert_heads", read "patched")
  nE_L14           every layer but 14 reads B's image K/V (necessity reference)
  nE_top2          every layer reads B's image K/V except heads 1 · 0 of layer 14, which read A's ("read": "clean")
Checks before the run (phase47_eh_check.py → closed/eh_check.json): heads = all 8 = sE_L14, heads [] = base_A, all 8
clean = nE_L14 (max |Δ| 0); the closed-loop path's first chunk agrees with the open-loop HeadPatcher rows (‖Δ‖ / ‖d‖
0.002–0.009 where base_A itself differs as much: batch numerics).
Criterion (human decision 12:40): Goal train, ratio of pair-mean B rates sE_top2 / sE_L14 ≥ 0.8 (point estimate) →
"confirmed closed-loop", else "weak closed-loop"; two-level bootstrap CI (pairs, then episodes; T105's scheme, seed 109);
necessity share (kv_img − nE_top2) / (kv_img − nE_L14) as a secondary number.

Usage (sc-layout venv):
  python phase47_closed.py list
  python phase47_closed.py run --slots 6:3 --no-lock
  python phase47_closed.py summary
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
CIRC = HERE.parent
for _p in (str(HERE), str(CIRC), str(CIRC.parent), str(CIRC.parent / "sae"), str(CIRC / "phase43")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

OUT = Path("/outputs/VLA-MI/circuit_tracing/phase47_heads/closed")
TOPK = Path("/outputs/VLA-MI/circuit_tracing/phase47_heads/libero_topk/topk_rank.json")
CONDS = ("sE_top2", "sE_L14", "base_B", "kv_img", "nE_top2", "nE_L14", "base_A")  # the criterion's two first
INIT_START = 20
ALL_L = list(range(18))
SEED = 109


def top2() -> tuple[int, list[int]]:
    hs = json.loads(TOPK.read_text())["sE"][:2]
    layers = {int(h[0]) for h in hs}
    assert len(layers) == 1, hs
    return layers.pop(), [int(h[1]) for h in hs]


def pairs() -> list[dict]:
    from phase43_paper import LONG_ROOT, libero_pairs

    return libero_pairs("class:follow") + libero_pairs("class:follow", LONG_ROOT)


def spec_for(cond: str, pair: dict) -> dict | None:
    if cond in ("base_A", "base_B"):
        return None
    L, heads = top2()
    base = {"source_map": {pair["instr_a"]: pair["instr_b"]}}
    kv = {"kv_img": ALL_L, "sE_L14": [L], "sE_top2": [L], "nE_L14": [x for x in ALL_L if x != L], "nE_top2": ALL_L}[cond]
    sp: dict[str, Any] = {**base, "kv": [{"layers": kv, "region": "img"}]}
    if cond == "sE_top2":
        sp["expert_heads"] = [{"layer": L, "heads": heads, "read": "patched"}]
    if cond == "nE_top2":
        sp["expert_heads"] = [{"layer": L, "heads": heads, "read": "clean"}]
    return sp


def jobs() -> list[dict]:
    out = []
    ps = pairs()
    for c in CONDS:  # condition-major (partial results stay balanced)
        for p in ps:
            out.append(dict(pair=p, cond=c, spec=spec_for(c, p), jd=OUT / c / p["id"], init_start=INIT_START,
                            variant=p["id"] if c == "base_B" else f"t_{p['id']}"))
    return out


def run(a: argparse.Namespace) -> None:
    import phase43_paper

    phase43_paper.run_jobs(jobs(), a)  # same launcher as T105 (memory gate, retries, job.json, patch_log.json)


def list_(a: argparse.Namespace) -> None:
    from phase43_paper import done

    js = jobs()
    n_done = sum(done(j["jd"]) for j in js)
    print(f"{len(js)} jobs ({n_done} done); top-2 = layer {top2()[0]} heads {top2()[1]}")
    print(json.dumps(spec_for("sE_top2", js[0]["pair"]), indent=1))


def episodes() -> Any:
    import pandas as pd

    from phase26_pairs import outcome

    P = {p["id"]: p for p in pairs()}
    rows = []
    for jf in sorted(OUT.glob("*/*/job.json")):
        job = json.loads(jf.read_text())
        ep = jf.parent / "episodes.jsonl"
        if not ep.exists() or job["pair"] not in P:
            continue
        r = P[job["pair"]]
        for line in ep.read_text().splitlines():
            e = json.loads(line)
            assert INIT_START <= e["init_idx"] < INIT_START + 10, (jf, e["init_idx"])
            rows.append(dict(pair=job["pair"], cond=job["cond"], suite=r["suite"], set=r["set"], init=e["init_idx"],
                             cls=outcome(e, r)))
    return pd.DataFrame(rows)


def ratio_boot(m1: dict, m2: dict, draws: int, rng: np.random.Generator) -> tuple[float, float, float]:
    """mean_p B1(p) / mean_p B2(p) over the pairs both have; two-level bootstrap (pairs, then binomial episodes)."""
    ps = sorted(set(m1) & set(m2))
    k1, n1 = np.array([m1[p].sum() for p in ps]), np.array([len(m1[p]) for p in ps])
    k2, n2 = np.array([m2[p].sum() for p in ps]), np.array([len(m2[p]) for p in ps])
    est = float((k1 / n1).mean() / max((k2 / n2).mean(), 1e-12))
    j = rng.integers(0, len(ps), (draws, len(ps)))
    r1 = rng.binomial(n1[j], k1[j] / n1[j]) / n1[j]
    r2 = rng.binomial(n2[j], k2[j] / n2[j]) / n2[j]
    out = r1.mean(1) / np.maximum(r2.mean(1), 1e-12)
    lo, hi = np.percentile(out, [2.5, 97.5])
    return est, float(lo), float(hi)


def summary(a: argparse.Namespace) -> None:
    import pandas as pd

    from phase43_stats import boot_mean, pair_matrix

    df = episodes()
    if df.empty:
        print("no episodes yet")
        return
    df.to_csv(OUT / "episodes.csv", index=False)
    rng = np.random.default_rng(SEED)
    rows = []
    sets = {s: df[df.set == s] for s in ("train", "compose", "object", "long_nat", "long_90")} | {
        "long": df[df.set.isin(["long_nat", "long_90"])], "all": df}
    for st, d in sets.items():
        if d.empty:
            continue
        for c in CONDS:
            if not (d.cond == c).any():
                continue
            r = dict(set=st, cond=c, pairs=d[d.cond == c].pair.nunique(), eps=int((d.cond == c).sum()))
            for cls in ("B", "A", "none"):
                r[cls], r[f"{cls}_lo"], r[f"{cls}_hi"] = boot_mean(pair_matrix(d, c, cls), a.draws, rng)
            rows.append(r)
        mb = {c: pair_matrix(d, c, "B") for c in CONDS if (d.cond == c).any()}
        if {"sE_top2", "sE_L14"} <= set(mb):
            est, lo, hi = ratio_boot(mb["sE_top2"], mb["sE_L14"], a.draws, rng)
            rows.append(dict(set=st, cond="ratio sE_top2/sE_L14", B=est, B_lo=lo, B_hi=hi))
        if {"kv_img", "nE_top2", "nE_L14"} <= set(mb):
            ps = sorted(set(mb["kv_img"]) & set(mb["nE_top2"]) & set(mb["nE_L14"]))
            k = {c: np.array([mb[c][p].mean() for p in ps]) for c in ("kv_img", "nE_top2", "nE_L14")}
            share = (k["kv_img"].mean() - k["nE_top2"].mean()) / max(k["kv_img"].mean() - k["nE_L14"].mean(), 1e-12)
            rows.append(dict(set=st, cond="share (kv_img−nE_top2)/(kv_img−nE_L14)", B=float(share)))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "rates.csv", index=False)
    tr = t[(t.set == "train") & (t.cond == "ratio sE_top2/sE_L14")]
    dec = None
    if len(tr):
        x = tr.iloc[0]
        dec = dict(ratio=x.B, lo=x.B_lo, hi=x.B_hi, confirmed=bool(x.B >= 0.8), confirmed_ci_lower=bool(x.B_lo >= 0.8))
    (OUT / "decision.json").write_text(json.dumps(dict(rule="Goal train: mean B(sE_top2) / mean B(sE_L14) ≥ 0.8 "
                                                            "(point estimate); human decision 12-31 12:40",
                                                       decision=dec, draws=a.draws, seed=SEED), indent=1))
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(t.round(3).to_string(index=False))
    print(json.dumps(dec))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["list", "run", "summary"])
    ap.add_argument("--slots", default="6:3")
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--video", default="first:1")
    ap.add_argument("--draws", type=int, default=10_000)
    a = ap.parse_args()
    {"list": list_, "run": run, "summary": summary}[a.cmd](a)


if __name__ == "__main__":
    main()
