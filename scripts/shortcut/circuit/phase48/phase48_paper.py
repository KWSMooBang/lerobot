"""T110 (phase 48): the PROTOCOL §5 conditions for GR00T N1.7 and MolmoAct2 — pairs, condition names, SC_PATCH specs,
jobs (used by phase48_models.py run --stages ...,paper) and statistics.

Pairs (PROTOCOL §2): a candidate is selected once its selection run (init 0–9) is complete and follow (B ≥ 8/10);
Goal train candidates additionally only as one of the first 3 follow pairs of their A task in train_order() — decided
once every earlier candidate of that task in the order is complete. Main runs: init 10–19, 10 episodes per condition;
variant t_<pair> (A's instruction, B's goal) for every condition except base_B (<pair>).

Patch specs go to other_models/patch_p48.py (loaders.py, "p48": true).

  python phase48_paper.py pairs [--model groot]          # selected pairs so far
  python phase48_paper.py list --model groot              # conditions per pair and job states
  python phase48_paper.py summary                         # paper_episodes.csv per model
  python phase48_paper.py stats --model groot             # phase43_stats on it (families of this file)
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
CIRCUIT = HERE.parent
for _p in (str(CIRCUIT), str(CIRCUIT.parent), str(CIRCUIT / "phase43"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phase48_models import LONG_ROOT, MODELS, OUT, PHASE30, candidates, n_b, train_order  # noqa: E402

INIT_MAIN, INIT_HO, EPISODES = 10, 20, 10
MOLMO_L = list(range(36))
MOLMO_STEPS = 10
GROOT_STEPS = 4
GROOT_VL = 4


def _win(w: str, n: int) -> list[int]:
    """L0-8 → [0..8]; ge18 → [18..n-1]."""
    if w.startswith("ge"):
        return list(range(int(w[2:]), n))
    a, b = w[1:].split("-")
    return list(range(int(a), int(b) + 1))


MOLMO_W = ("L0-8", "L9-17", "L18-26", "L27-35")
FAMILIES = {
    "molmoact2": {
        "E0": ["base_A", "base_B"],
        "E1": ["kv_text", "kv_instr", "kv_post", "kv_setup", "kv_state", "kv_tail",
               "nec_instr", "nec_post", "nec_setup", "nec_state", "nec_tail", "rs_instr", "rs_post",
               "rot_post", "rot_instr"],
        "E2": [f"kv_post_{w}" for w in (*MOLMO_W, "L19-24", "ge18", "ge27")]
              + ["nec_post_L18-26", "nec_post_L19-24", "nec_post_L18-35"],
        "E4": ["k_post", "v_post", "pre:kv_post", "post:kv_post"]
              + [f"kv_post@s{k}-{k}" for k in range(MOLMO_STEPS)] + [f"kv_post@s{k}-9" for k in range(1, 9)],
        "E3": [f"frzT_post_{w}" for w in MOLMO_W] + [f"openT_post_{w}" for w in MOLMO_W],
        "E3r": [f"res_instr_s{s}_e35" for s in range(0, 31, 3)],
    },
    "groot": {
        "E0": ["base_A", "base_B"],
        "E1": ["vl_img", "vl_front", "vl_wrist", "vl_text", "vl_instr", "vl_tail", "vl_wrap",
               "nec_front", "nec_wrist", "nec_instr", "rs_img", "rs_text", "rot_img", "rot_text",
               "feat_instr", "feat_text"],
        "E4": ["pre:vl_all", "post:vl_all"] + [f"vl_all@s{k}-{k}" for k in range(GROOT_STEPS)]
              + ["vl_all@s1-3", "vl_all@s2-3"],
        # frz_WA / frz_WT / frz_AT: the wrist route (PROTOCOL §5), added 12-31 07:38 because E1's vl_img and vl_wrist
        # were not "no effect" (B CI upper ≥ .05 at 25 train pairs)
        "E3": [f"frzT_img_V{v}" for v in range(GROOT_VL)] + [f"openT_img_V{v}" for v in range(GROOT_VL)]
              + ["frz_WA", "frz_WT", "frz_AT"],
        "E3r": [f"res_instr_s{s}_e15" for s in range(0, 15, 2)] + ["res_instr_s16"],
    },
}
ORDER = ("E0", "E1", "E3", "E4", "E2", "E3r")  # main claims first (condition-major within a family), as T105 CALVIN
EQ_ONLY = {"molmoact2": ("rot_post", "rot_instr", "res_instr_"), "groot": ("rot_text", "res_instr_")}
G_REG = {"img": "img", "front": "img_front", "wrist": "img_wrist", "text": "text", "instr": "instr", "tail": "tail",
         "wrap": "wrap", "all": "all"}


# ---------------------------------------------------------------------------------------------------- pairs


@lru_cache(maxsize=None)
def _pair_table() -> dict[str, dict]:
    import pandas as pd

    rows = {}
    for root in (PHASE30, LONG_ROOT):
        for r in pd.read_csv(root / "pairs.csv").to_dict("records"):
            rows[r["id"]] = dict(r, root=str(root))
    return rows


@lru_cache(maxsize=None)
def _tok(model: str):  # noqa: ANN202
    from transformers import AutoTokenizer

    if model == "groot":
        sys.path.insert(0, str(CIRCUIT.parent / "other_models"))
        from loaders import QWEN3VL_PROC

        return AutoTokenizer.from_pretrained(QWEN3VL_PROC)
    from huggingface_hub import snapshot_download

    return AutoTokenizer.from_pretrained(snapshot_download("allenai/MolmoAct2-LIBERO", local_files_only=True),
                                         trust_remote_code=True)


def n_instr_tokens(model: str, instr: str) -> int:
    """Instruction-word tokens as the regions of patch_p48 see them (MolmoAct2: after "The task is to", with its
    leading space; GR00T: right after <|vision_end|>)."""
    t = _tok(model)
    return len(t((" " if model == "molmoact2" else "") + instr, add_special_tokens=False)["input_ids"])


def _pool(pair: dict) -> list[str]:
    from phase43_paper import _pool as pool_suite
    from phase43_paper import _pool_long

    a, b = pair["instr_a"], pair["instr_b"]
    src = _pool_long(int(pair["a"])) if pair["suite"] == "libero_10" else pool_suite(pair["suite"])
    return [c for c in src if c not in (a, b)]


def selected_pairs(model: str) -> list[dict]:
    """Pairs selected so far (definitive): PROTOCOL §2."""
    table = _pair_table()
    out = []
    order = train_order()
    tasks: dict[str, list[str]] = {}
    for cid in order:
        tasks.setdefault(cid.split("b")[0], []).append(cid)
    for _a, cids in tasks.items():
        follow = 0
        for cid in cids:
            n, b = n_b(OUT / model / "select" / cid)
            if n < 10:
                break  # undecided from here on
            if b >= 8:
                follow += 1
                out.append(cid)
                if follow == 3:
                    break
    for c in candidates():
        if c["set"] == "train":
            continue
        n, b = n_b(OUT / model / "select" / c["id"])
        if n >= 10 and b >= 8:
            out.append(c["id"])
    rows = []
    for cid in out:
        p = dict(table[cid])
        p["ntok_a"], p["ntok_b"] = n_instr_tokens(model, p["instr_a"]), n_instr_tokens(model, p["instr_b"])
        p["equal_len"] = p["ntok_a"] == p["ntok_b"]
        rows.append(p)
    return rows


# ---------------------------------------------------------------------------------------------------- conditions


def conds_for(model: str, pair: dict, families: tuple[str, ...] = ORDER) -> list[str]:
    out = []
    for f in families:
        for c in FAMILIES[model].get(f, []):
            if c.startswith(EQ_ONLY[model]) and not pair["equal_len"]:
                continue
            out.append(c)
    return out


def family_of(model: str, cond: str) -> str:
    for f, cs in FAMILIES[model].items():
        if cond in cs:
            return f
    return "ho" if cond.startswith("res_instr_") else "?"


def spec_for(model: str, cond: str, pair: dict) -> dict | None:
    """SC_PATCH spec (None = no patch)."""
    if cond in ("base_A", "base_B"):
        return None
    a, b = pair["instr_a"], pair["instr_b"]
    sp: dict = {"p48": True, "source_map": {a: b}}
    if ":" in cond:  # pre: / post:
        when, cond = cond.split(":", 1)
        sp["when"] = when
    if "@s" in cond:
        cond, st = cond.split("@s")
        s0, s1 = map(int, st.split("-"))
        sp["steps"] = list(range(s0, s1 + 1))
    g = model == "groot"
    nL = len(MOLMO_L)

    def reg(r: str) -> str:
        return G_REG[r] if g else r

    if cond.startswith(("kv_", "vl_")):
        r = cond[3:]
        if not g and ("_L" in r or "_ge" in r):
            r, w = r.split("_", 1)
            sp["layers"] = _win(w, nL)
        sp["patch"] = [{"region": reg(r), "src": "B"}]
    elif cond.startswith("nec_"):
        r = cond[4:]
        if not g and ("_L" in r or "_ge" in r):
            r, w = r.split("_", 1)
            sp["layers"] = _win(w, nL)
        sp |= {"base": "B", "patch": [{"region": reg(r), "src": "A"}]}
    elif cond.startswith("rs_"):
        pool = _pool(pair)
        if not pool:
            raise ValueError(f"no resample instruction C for {pair['id']}")
        sp |= {"base": "B", "patch": [{"region": reg(cond[3:]), "src": "C"}], "alt_map": {a: pool}, "alt_seed": 105}
    elif cond.startswith("rot_"):
        sp |= {"patch": [{"region": reg(cond[4:]), "src": "rot"}], "rot_seed": 1}
    elif cond.startswith("feat_"):
        sp |= {"stage": "feat", "patch": [{"region": cond[5:], "src": "B"}]}
    elif cond in ("k_post", "v_post"):
        sp |= {"part": cond[0], "patch": [{"region": "post", "src": "B"}]}
    elif g and cond in ("frz_WA", "frz_WT", "frz_AT"):  # T105's: edges at every vl layer, the DiT reads the wrist
        q, k = {"frz_WA": ("img_wrist", "img_front"), "frz_WT": ("img_wrist", "text"),
                "frz_AT": ("img_front", "text")}[cond]
        sp |= {"edges": {"layers": list(range(GROOT_VL)), "q": q, "k": k}, "patch": [{"region": "img_wrist", "src": "E"}]}
    elif cond.startswith(("frzT_", "openT_")):
        if g:
            v = int(cond.split("_V")[1])
            lay = [v] if cond.startswith("frzT") else [x for x in range(GROOT_VL) if x != v]
            sp |= {"edges": {"layers": lay}, "patch": [{"region": "img", "src": "E"}]}
        else:
            w = _win(cond.split("_post_")[1], nL)
            lay = w if cond.startswith("frzT") else [x for x in range(nL) if x not in w]
            sp |= {"edges": {"layers": lay}, "patch": [{"region": "post", "src": "E"}]}
    elif cond.startswith("res_instr_s"):
        rest = cond[len("res_instr_s"):]
        s, e = (int(rest), int(rest)) if "_e" not in rest else map(int, rest.split("_e"))
        sp |= {"resid": {"s": s, "e": e}, "base": "E", "patch": [{"region": "instr", "src": "A"}]}
    else:
        raise ValueError(cond)
    return sp


# ---------------------------------------------------------------------------------------------------- jobs


def job(model: str, pair: dict, cond: str, ho: bool = False) -> dict:
    m = MODELS[model]
    jd = OUT / model / ("res_ho" if ho else "paper") / pair["id"] / cond
    variant = pair["id"] if cond == "base_B" else f"t_{pair['id']}"
    root = Path(pair["root"])
    args = ["--policy", "pi05", "--suite", pair["suite"], "--condition", "custom", "--variants-dir",
            str(root / "variants"), "--variants", variant, "--episodes", str(EPISODES), "--init-start",
            str(INIT_HO if ho else INIT_MAIN), "--video", "first:1", "--checkpoint", m["ckpt"], "--n-action-steps",
            m["steps"], "--out", str(jd)]
    return dict(model=model, name=f"{'ho' if ho else 'paper'} {pair['id']} {cond}", jd=jd, args=args, n_ep=EPISODES,
                mem=m["mem"], spec=spec_for(model, cond, pair), pair=pair["id"], cond=cond)


def paper_jobs(model: str) -> list[dict]:
    """Main-run jobs of the pairs selected so far, family-major (ORDER), condition-major within a family."""
    pairs = selected_pairs(model)
    out = []
    for f in ORDER:
        for c in FAMILIES[model].get(f, []):
            for p in pairs:
                if c in conds_for(model, p, (f,)):
                    try:
                        out.append(job(model, p, c))
                    except ValueError as e:
                        print(f"[skip] {model} {p['id']} {c}: {e}", flush=True)
    return out


# ---------------------------------------------------------------------------------------------------- residual held-out

E_END = {"molmoact2": 35, "groot": 15}
HO_E = {"molmoact2": list(range(6, 31, 4)), "groot": list(range(2, 15, 2))}


def selection_complete(model: str) -> bool:
    """Every candidate that can still change the selected set has its selection run complete."""
    order = train_order()
    tasks: dict[str, list[str]] = {}
    for cid in order:
        tasks.setdefault(cid.split("b")[0], []).append(cid)
    for cids in tasks.values():
        follow = 0
        for cid in cids:
            n, b = n_b(OUT / model / "select" / cid)
            if n < 10:
                return False
            follow += int(b >= 8)
            if follow == 3:
                break
    return all(n_b(OUT / model / "select" / c["id"])[0] >= 10 for c in candidates() if c["set"] != "train")


def _b_rate(model: str, sub: str, pid: str, cond: str) -> float | None:
    from phase26_pairs import outcome

    ep = OUT / model / sub / pid / cond / "episodes.jsonl"
    if not ep.exists():
        return None
    es = [json.loads(x) for x in ep.read_text().splitlines()]
    if len(es) < EPISODES:
        return None
    r = _pair_table()[pid]
    return sum(outcome(e, r) == "B" for e in es) / len(es)


def scan_name(model: str, s: int, e: int | None = None) -> str:
    if model == "groot" and s == 16:
        return "res_instr_s16"
    return f"res_instr_s{s}_e{E_END[model] if e is None else e}"


def res_plan(model: str) -> dict | None:
    """PROTOCOL §5 E3r: ℓs from the main-run s-scan (pair-mean B ratio to s0 ≥ 0.8, the largest s), once the
    selection and every s-scan job of the equal-length pairs are complete; None before that."""
    if not selection_complete(model):
        return None
    pairs = [p for p in selected_pairs(model) if p["equal_len"]]
    s_grid = list(range(0, 31, 3)) if model == "molmoact2" else list(range(0, 17, 2))
    curve = {}
    for s in s_grid:
        rates = [_b_rate(model, "paper", p["id"], scan_name(model, s)) for p in pairs]
        if not pairs or any(r is None for r in rates):
            return None
        curve[s] = sum(rates) / len(rates)
    b0 = curve[0]
    ls = max(s for s in s_grid if b0 > 0 and curve[s] >= 0.8 * b0) if b0 > 0 else None
    return {"pairs": [p["id"] for p in pairs], "curve": curve, "b0": b0, "ls": ls}


def ho_jobs(model: str) -> list[dict]:
    """Held-out (init 20–29) jobs: base_B · s0_end · sℓs_end · sℓs_e{e} (e ≥ ℓs, e in the grid)."""
    plan = res_plan(model)
    if plan is None or plan["ls"] is None:
        return []
    ls = plan["ls"]
    conds = ["base_B", scan_name(model, 0), scan_name(model, ls)]
    if not (model == "groot" and ls == 16):
        conds += [scan_name(model, ls, e) for e in HO_E[model] if e >= ls]
    pairs = {p["id"]: p for p in selected_pairs(model)}
    out = []
    for c in dict.fromkeys(conds):
        for pid in plan["pairs"]:
            out.append(job(model, pairs[pid], c, ho=True))
    return out


# ---------------------------------------------------------------------------------------------------- summary


def summary(a: argparse.Namespace) -> None:
    import pandas as pd

    from phase26_pairs import outcome

    for model in ([a.model] if a.model else list(MODELS)):
        table = _pair_table()
        rows = []
        for sub in ("paper", "res_ho"):
            for jf in sorted((OUT / model / sub).glob("*/*/job.json")):
                jb = json.loads(jf.read_text())
                ep = jf.parent / "episodes.jsonl"
                if not ep.exists():
                    continue
                pid, cond = jf.parent.parent.name, jf.parent.name
                r = table[pid]
                for line in ep.read_text().splitlines():
                    e = json.loads(line)
                    rows.append(dict(pair=pid, cond=cond, suite=r["suite"], set=_set_name(r), init=e["init_idx"],
                                     cls=outcome(e, r), grasp=e.get("first_grasp_object"), steps=e.get("n_steps"),
                                     split=sub, gpu=jb.get("gpu")))
        if not rows:
            print(f"{model}: no episodes yet")
            continue
        df = pd.DataFrame(rows)
        df.to_csv(OUT / model / "paper_episodes.csv", index=False)
        d = df[df.split == "paper"]
        t = d.groupby(["set", "cond"]).cls.value_counts(normalize=True).unstack(fill_value=0)
        t["pairs"] = d.groupby(["set", "cond"]).pair.nunique()
        t["eps"] = d.groupby(["set", "cond"]).size()
        with pd.option_context("display.max_rows", 500, "display.width", 200):
            print(f"== {model}\n{t.round(3).to_string()}")


def _set_name(r: dict) -> str:
    """phase43's set names (Long pairs split into nat / 90)."""
    return str(r["set"])


def stats(a: argparse.Namespace) -> None:
    import pandas as pd

    from phase43_stats import SEED, summarize

    df = pd.read_csv(OUT / a.model / "paper_episodes.csv")
    df = df[df.split == "paper"]
    fams = {f: FAMILIES[a.model][f] for f in ORDER if f in FAMILIES[a.model]}
    rates, comp = summarize(df, a.draws, fams, unit="pair")
    out = OUT / a.model / "stats"
    out.mkdir(parents=True, exist_ok=True)
    rates.to_csv(out / "rates.csv", index=False)
    comp.to_csv(out / "comparisons.csv", index=False)
    (out / "stats_meta.json").write_text(json.dumps(dict(draws=a.draws, seed=SEED, unit="pair")))
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(rates.round(3).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pairs")
    p.add_argument("--model", default=None)
    p = sub.add_parser("list")
    p.add_argument("--model", required=True)
    p = sub.add_parser("summary")
    p.add_argument("--model", default=None)
    p = sub.add_parser("res-plan")
    p.add_argument("--model", required=True)
    p = sub.add_parser("stats")
    p.add_argument("--model", required=True)
    p.add_argument("--draws", type=int, default=10000)
    a = ap.parse_args()
    if a.cmd == "pairs":
        for m in ([a.model] if a.model else list(MODELS)):
            ps = selected_pairs(m)
            print(f"== {m}: {len(ps)} pairs")
            for p in ps:
                print(f"  {p['id']:10s} {p['set']:8s} eq={p['equal_len']} ({p['ntok_a']}/{p['ntok_b']})")
    elif a.cmd == "list":
        js = paper_jobs(a.model)
        done = sum(1 for j in js if (j["jd"] / "episodes.jsonl").exists()
                   and len((j["jd"] / "episodes.jsonl").read_text().splitlines()) >= j["n_ep"])
        print(f"{len(js)} jobs, {done} done")
        from collections import Counter

        print(Counter(family_of(a.model, j["cond"]) for j in js))
    elif a.cmd == "summary":
        summary(a)
    elif a.cmd == "res-plan":
        print(json.dumps(res_plan(a.model), indent=1), selection_complete(a.model))
        print(len(ho_jobs(a.model)), "held-out jobs")
    else:
        stats(a)


if __name__ == "__main__":
    main()
