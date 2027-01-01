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


def check_logs() -> dict:
    """Patch-log checks per job: kv calls = (layers patched) × prefix calls (> 0), diff_norm > 0, layer 14 in the kv
    set except nE_L14, expert_heads (layer 14, heads [1, 0], read patched / clean) set once per call and swapped at each
    of the 10 denoising steps in sE_top2 / nE_top2 only; base_* have no patch."""
    n_lay = {"kv_img": 18, "nE_top2": 18, "nE_L14": 17, "sE_L14": 1, "sE_top2": 1}
    read = {"sE_top2": "patched", "nE_top2": "clean"}
    heads = top2()[1]
    out = {}
    for c in CONDS:
        bad, n = [], 0
        for jd in sorted(p for p in (OUT / c).glob("*") if p.is_dir()):
            n += 1
            lf = jd / "patch_log.json"
            if c.startswith("base"):
                if lf.exists():
                    bad.append(jd.name)
                continue
            if not lf.exists():
                bad.append(jd.name)
                continue
            d = json.loads(lf.read_text())
            s, sp = d["stats"], d["spec"]
            calls = s.get("source", {}).get("calls", 0)
            kv = [v for k, v in s.items() if k.startswith("kv ")]
            ok = calls > 0 and len(kv) == 1 and kv[0]["calls"] == n_lay[c] * calls and kv[0]["diff_norm"] > 0
            ok = ok and len(sp["kv"][0]["layers"]) == n_lay[c] and (14 in sp["kv"][0]["layers"]) == (c != "nE_L14")
            if c in read:
                eh = s.get("expert_heads", {})
                ok = ok and sp.get("expert_heads") == [{"layer": 14, "heads": heads, "read": read[c]}]
                ok = ok and eh.get("L14 setup") == calls and eh.get("L14 attn") == 10 * calls
            else:
                ok = ok and not sp.get("expert_heads") and "expert_heads" not in s
            if not ok:
                bad.append(jd.name)
        out[c] = dict(jobs=n, bad=bad)
    return out


def share_boot(mk: dict, mt: dict, ml: dict, draws: int, rng: np.random.Generator) -> tuple[float, float, float]:
    """(mean B_k − mean B_t) / (mean B_k − mean B_l) over the pairs all three have; same two-level bootstrap."""
    ps = sorted(set(mk) & set(mt) & set(ml))
    kn = [(np.array([m[p].sum() for p in ps]), np.array([len(m[p]) for p in ps])) for m in (mk, mt, ml)]
    (k1, n1), (k2, n2), (k3, n3) = kn
    est = float(((k1 / n1).mean() - (k2 / n2).mean()) / max((k1 / n1).mean() - (k3 / n3).mean(), 1e-12))
    j = rng.integers(0, len(ps), (draws, len(ps)))
    r = [rng.binomial(n[j], k[j] / n[j]) / n[j] for k, n in kn]
    out = (r[0].mean(1) - r[1].mean(1)) / np.maximum(r[0].mean(1) - r[2].mean(1), 1e-12)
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
    chk = check_logs()
    (OUT / "checks.json").write_text(json.dumps(chk, indent=1))
    print("patch-log checks:", {c: (v["jobs"], len(v["bad"])) for c, v in chk.items()})
    rng = np.random.default_rng(SEED)
    rng_x = np.random.default_rng([SEED, 1])  # added 01-01 for the secondary CIs, so the numbers drawn from rng stay put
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
            _, lo, hi = share_boot(mb["kv_img"], mb["nE_top2"], mb["nE_L14"], a.draws, rng_x)
            rows.append(dict(set=st, cond="share (kv_img−nE_top2)/(kv_img−nE_L14)", B=float(share), B_lo=lo, B_hi=hi))
        for num, den in (("sE_L14", "kv_img"), ("sE_top2", "kv_img")):  # sufficiency against the all-layer patch
            if {num, den} <= set(mb):
                est, lo, hi = ratio_boot(mb[num], mb[den], a.draws, rng_x)
                rows.append(dict(set=st, cond=f"ratio {num}/{den}", B=est, B_lo=lo, B_hi=hi))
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


def figure(a: argparse.Namespace) -> None:
    """closed/outcomes_{set}.png: share of episodes ending as B / A / another training goal / none per condition
    (pair means from rates.csv; 'other' = 1 − B − A − none)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    t = pd.read_csv(OUT / "rates.csv")
    groups = [("A's run, image K/V from B added", ["base_A", "sE_top2", "sE_L14", "kv_img"]),
              ("all-layer patch, A put back", ["kv_img", "nE_L14", "nE_top2", "base_B"])]
    label = {"base_A": "A (no patch)", "sE_top2": "L14 heads 1, 0 read B", "sE_L14": "L14 (all 8 heads) reads B",
             "kv_img": "all 18 layers read B", "nE_L14": "all but L14 read B", "nE_top2": "all read B but L14 h1, h0",
             "base_B": "B (no patch)"}
    col = {"B": "#257de0", "A": "#f47230", "other": "#00b894", "none": "#c2c2c2"}
    ink, ink2 = "#191919", "#666666"
    for st, title in (("train", "Goal train, 88 pairs"), ("all", "all 106 pairs")):
        d = t[t.set == st].set_index("cond")
        d["other"] = (1 - d.B - d.A - d.none).clip(lower=0)
        fig, axes = plt.subplots(2, 1, figsize=(7.6, 4.6), gridspec_kw=dict(hspace=0.55))
        for ax, (gname, conds) in zip(axes, groups):
            for i, c in enumerate(conds):
                x0 = 0.0
                for cls in ("B", "A", "other", "none"):
                    v = d.loc[c, cls]
                    ax.barh(i, v, left=x0, height=0.62, color=col[cls], edgecolor="#ffffff", linewidth=1.5)
                    x0 += v
                ax.text(1.03, i, f"B {d.loc[c, 'B']:.2f} [{d.loc[c, 'B_lo']:.2f}, {d.loc[c, 'B_hi']:.2f}]",
                        va="center", ha="left", fontsize=8.5, color=ink)
            ax.set_yticks(range(len(conds)), [label[c] for c in conds], fontsize=9, color=ink)
            ax.invert_yaxis()
            ax.set_xlim(0, 1)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".5", ".75", "1"], fontsize=8, color=ink2)
            ax.set_title(gname, fontsize=9.5, color=ink2, loc="left")
            for sp in ("top", "right", "left"):
                ax.spines[sp].set_visible(False)
            ax.spines["bottom"].set_color("#c2c2c2")
            ax.tick_params(length=0)
        axes[-1].set_xlabel("share of episodes (held-out init 20-29, 10 per pair)", fontsize=8.5, color=ink2)
        hs = [plt.Rectangle((0, 0), 1, 1, color=col[k]) for k in ("B", "A", "other", "none")]
        fig.legend(hs, ["B's task done", "A's task done", "another training task", "none"], loc="lower left",
                   ncol=4, fontsize=8.5, frameon=False, bbox_to_anchor=(0.02, 0.94), labelcolor=ink2)
        fig.suptitle(f"pi0.5 LIBERO, expert layer 14 heads: closed-loop outcomes ({title})", fontsize=10.5,
                     color=ink, x=0.02, ha="left", y=1.04)
        fig.savefig(OUT / f"outcomes_{st}.png", dpi=160, bbox_inches="tight", facecolor="#ffffff")
        plt.close(fig)
        print(OUT / f"outcomes_{st}.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["list", "run", "summary", "figure"])
    ap.add_argument("--slots", default="6:3")
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--video", default="first:1")
    ap.add_argument("--draws", type=int, default=10_000)
    a = ap.parse_args()
    {"list": list_, "run": run, "summary": summary, "figure": figure}[a.cmd](a)


if __name__ == "__main__":
    main()
