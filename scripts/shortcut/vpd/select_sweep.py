"""Apply the PREREG addendum-B selection rule to the stage-2 sweep (heldout final eval of each run).

    .venv312/bin/python scripts/shortcut/vpd/select_sweep.py [--root .../vpd/stage2/sweep] [--out <dir>]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SIGMA_RANK = 1024 + 256 + 256 + 1024  # expert L16 q, k, v, o


def row(p: Path) -> dict:
    s = json.loads((p / "summary.json").read_text())
    h = s["final"]["heldout"]
    ev = [json.loads(x) for x in (p / "evals.jsonl").read_text().splitlines() if x.strip()]
    r = {
        "coeff_imp": s["coeff_imp"], "steps": s["steps_done"], "L0": h["l0/total_ae_per_pos"], "L0_gt0.1": h["l0_gt0.1/total_ae_per_pos"],
        "PGD20": h["PGDRecon_20step"], "PGD40": h.get("PGDRecon_40step"), "PGD80": h.get("PGDRecon_80step"), "PGD160": h["PGDRecon_160step"],
        "D_zero": h["D_zero_masked"], "D_unmasked": h["D_unmasked"], "D_ci": h["D_ci_masked"], "D_stoch": h["D_stoch_masked"],
        "D_rounded": h["D_rounded_masked"], "D_ones_delta": h["D_ones_with_delta"], "step_s": s["step_s_median"],
        "periodic_PGD20_last3": [e.get("PGDRecon_20step") for e in ev[-3:]], "periodic_L0_last3": [e.get("l0/total_ae_per_pos") for e in ev[-3:]],
    }
    z = r["D_zero"]
    r["c_pgd20"] = r["PGD20"] <= 0.5 * z
    r["c_pgd160"] = r["PGD160"] <= z
    r["c_faith"] = r["D_unmasked"] <= 1e-3 * z
    r["c_l0"] = r["L0"] <= 0.25 * SIGMA_RANK
    r["collapse"] = r["D_ci"] >= 0.9 * z
    return r


def choose(rows: list[dict]) -> tuple[dict, str]:
    def pick(c: list[dict]) -> dict:
        c = sorted(c, key=lambda r: r["L0"])
        best = c[0]
        near = [r for r in c if r["L0"] <= 1.1 * best["L0"]]
        return min(near, key=lambda r: r["PGD20"])

    full = [r for r in rows if r["c_pgd20"] and r["c_pgd160"] and r["c_faith"] and r["c_l0"]]
    if full:
        return pick(full), "rule 2: feasible (all four conditions)"
    no160 = [r for r in rows if r["c_pgd20"] and r["c_faith"] and r["c_l0"]]
    if no160:
        return pick(no160), "rule 3a: feasible without the PGD160 condition"
    l0ok = [r for r in rows if r["c_l0"]]
    if l0ok:
        return min(l0ok, key=lambda r: r["PGD20"]), "rule 3b: no coefficient met the robustness threshold — smallest PGD20 among L0 ≤ 640 (FLAGGED)"
    return min(rows, key=lambda r: r["PGD20"]), "rule 3c: no run with L0 ≤ 640 — smallest PGD20 overall (FLAGGED)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/data0/woosung/datasets/VLA-shortcut-exps/vpd/stage2/sweep")
    ap.add_argument("--out", default="/outputs/VLA-shortcut-exps/vpd/stage2")
    a = ap.parse_args()
    rows = sorted((row(p) for p in Path(a.root).glob("imp*") if (p / "summary.json").exists()), key=lambda r: r["coeff_imp"])
    chosen, why = choose(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sweep_selection.json").write_text(json.dumps({"rows": rows, "chosen": chosen["coeff_imp"], "why": why}, indent=1) + "\n")
    cols = ["coeff_imp", "L0", "L0_gt0.1", "PGD20", "PGD40", "PGD80", "PGD160", "D_zero", "D_unmasked", "D_ci", "D_stoch", "c_pgd20", "c_pgd160", "c_faith", "c_l0", "collapse"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(f"{r[c]:.3g}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
    (out / "sweep_table.md").write_text("\n".join(lines) + f"\n\nchosen: {chosen['coeff_imp']} — {why}\n")
    print("\n".join(lines))
    print(f"chosen: {chosen['coeff_imp']} — {why}")


if __name__ == "__main__":
    main()
