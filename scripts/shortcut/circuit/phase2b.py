"""Circuit tracing phase 2b on π0.5 (pi05lib): stricter faithfulness check + VLM transcoder diagnosis.

Compared with phase2.py:
  * more observations (`--per-suite`, random frame in 20–80% of the episode), steps 0/4/9
  * 20 targets: v_k[p, d] for chunk positions p ∈ {0, 10, 25, 49} × dims d ∈ {x, y, z, grip}, plus the chunk
    mean of each dim
  * node sets per target AND per stream: VLM (prefix) and action expert separately, top-`--top` by |TE| and
    `--n-mid` drawn from ranks top+1…1000 of that stream — so VLM features are tested on their own
  * every node is ablated once in the ORIGINAL fp32 π0.5 (fresh prefix pass + step k from the same x_k);
    the change of the whole velocity chunk gives the actual Δ of all 20 targets at once
  * joint ablations: the top-10 nodes of a stream (and top-10 of both) removed together vs Σ predicted TE
  * pre-registered gate: for each stream and step, median Spearman(|pred|, |actual|) over obs × target on the
    top set ≥ 0.5; reported with a bootstrap CI over observations

VLM diagnosis (same pass):
  * error-node contributions by VLM layer and prefix token group (cam1 = agent view, cam2 = wrist, text)
  * real error ablation in the original model: replace one VLM layer's MLP output by its transcoder output
    (y − ε) — per layer, per token group (all layers), and all VLM layers — and measure the velocity change,
    compared with the linear prediction (−Σ error contribution)
  * error energy vs error effect per group: share of ‖ε‖² vs share of Σ|error contribution|

Usage: PYTHONPATH=src <venv>/bin/python scripts/shortcut/circuit/phase2b.py --out <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SHORTCUT = HERE.parent
for p in (str(HERE), str(SHORTCUT), str(SHORTCUT / "sae"), str(SHORTCUT / "train")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import numpy as np  # noqa: E402

TC_ROOT = "/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase1/full"
DIMS = {"x": 0, "y": 1, "z": 2, "grip": 6}
POSITIONS = (0, 10, 25, 49)
GROUPS = ("cam1", "cam2", "cam3", "text")  # prefix positions // 256, clamped (cam2 = wrist)


def targets() -> list[tuple[str, str, Any]]:
    """(name, dim name, fn(v (50, D)) -> scalar) on one observation's velocity chunk."""
    out = []
    for dn, d in DIMS.items():
        for p in POSITIONS:
            out.append((f"{dn}@{p}", dn, lambda v, p=p, d=d: v[p, d]))
        out.append((f"{dn}@mean", dn, lambda v, d=d: v[:, d].mean()))
    return out


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra, rb = a.argsort().argsort(), b.argsort().argsort()
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=1, help="model GPU")
    ap.add_argument("--tc-gpu", type=int, default=2, help="transcoder GPU")
    ap.add_argument("--model", default="pi05lib")
    ap.add_argument("--tc-root", default=TC_ROOT)
    ap.add_argument("--per-suite", type=int, default=3)
    ap.add_argument("--steps", default="0,4,9")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--n-mid", type=int, default=20)
    ap.add_argument("--n-joint", type=int, default=10)
    ap.add_argument("--max-obs", type=int, default=0, help="smoke: stop after this many observations")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-root", default=os.environ.get("SC_OUT_ROOT", "/outputs/VLA-shortcut-exps"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = f"{args.gpu},{args.tc_gpu}"  # cuda:0 model, cuda:1 transcoders

    import pandas as pd
    import torch
    from collect import dataset_source, episode_table, gpu_lock, noise_for, resolve_model
    from lrm import NormLin, Parts, step_from, trace_forward
    from lrm_tc import attribute_tc, freeze_tc, load_transcoders
    from torch.utils.data import DataLoader, Subset

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    steps = [int(s) for s in args.steps.split(",")]
    tgts = targets()
    t0 = time.time()
    meta = json.loads((Path(args.tc_root) / "meta_gpu1.json").read_text())
    ev_eps = meta["eval_episodes"]
    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu, args.tc_gpu], allow_any=True)  # GPUs 1, 2: explicit instruction for this task
        from common import load_policy

        m = resolve_model(args.model, Path(args.out_root))
        policy, pre, *_ = load_policy("pi05", m["ckpt"], "libero_spatial", 10, "cuda", m["adapter"])
        table = episode_table(Path(args.out_root)).set_index("episode_index")
        repo, root, rev = dataset_source(Path(args.out_root))
        ds = LeRobotDataset(repo, root=root, revision=rev, episodes=ev_eps)
        cols = ds.hf_dataset.select_columns(["episode_index", "frame_index"]).to_pandas()
        rng = np.random.default_rng(args.seed)
        obs_eps = []
        for s in sorted(table.loc[ev_eps, "suite"].unique()):
            eps = [e for e in ev_eps if table.loc[e, "suite"] == s]
            obs_eps += sorted(rng.choice(eps, args.per_suite, replace=False).tolist())
        picks = []
        for e in obs_eps:
            ii = cols.index[cols.episode_index == e].to_numpy()
            picks.append(int(ii[int(len(ii) * rng.uniform(0.2, 0.8))]))
        if args.max_obs:
            picks, obs_eps = picks[: args.max_obs], obs_eps[: args.max_obs]

        model = policy.model
        model.to(torch.float32)
        model.paligemma_with_expert.precision = torch.float32
        model.requires_grad_(False)
        parts = Parts.from_model(model)
        tc_pre, tc_suf = load_transcoders(Path(args.tc_root), "cuda:1")
        cfg = policy.config
        log(f"obs episodes {obs_eps}; {len(tgts)} targets; steps {steps}")

        def prep(batch: Any) -> tuple[Any, ...]:
            obs = pre(batch)
            images, img_masks = policy._preprocess_images(obs)
            return images, img_masks, obs["observation.language.tokens"], obs["observation.language.attention_mask"]

        variants = {"full": NormLin("full"), "frozen": NormLin("frozen")}
        rows_ex, rows_comp, rows_node, rows_joint, rows_err, rows_grp = [], [], [], [], [], []
        for oi, idx in enumerate(picks):
            batch = next(iter(DataLoader(Subset(ds, [idx]), batch_size=1)))
            ep, fr = int(batch["episode_index"][0]), int(batch["frame_index"][0])
            suite = table.loc[ep, "suite"]
            noise = noise_for(np.array([ep]), np.array([fr]), (cfg.chunk_size, cfg.max_action_dim), 0).cuda()
            with torch.no_grad():
                images, img_masks, tokens, masks = prep(batch)
                pe, ppad, patt = model.embed_prefix(images, img_masks, tokens, masks)
            fz = trace_forward(parts, pe, ppad, patt, noise)
            tf = freeze_tc(parts, fz, tc_pre, tc_suf, steps)
            lp = fz.prefix_pad.shape[1]
            valid = fz.prefix_pad[0].cpu()
            grp = torch.clamp(torch.arange(lp) // 256, max=3)
            for k in steps:
                vk = fz.v[k][0]
                base = dict(obs=oi, ep=ep, frame=fr, suite=suite, k=k)
                # ---------------- attributions: every target × variant
                att: dict[str, dict[str, dict[str, Any]]] = {}
                for tname, _, fn in tgts:
                    att[tname] = {}
                    for vn, nl in variants.items():
                        a = attribute_tc(parts, fz, tf, tc_pre, tc_suf, k, lambda v, fn=fn: fn(v[0]), nl)
                        a = {
                            "J": a["J"], "b_eff": a["b_eff"], "exact": float((a["v"] - fz.v[k]).abs().max()),
                            "in_prefix": a["in_prefix"][0].cpu(), "in_x": a["in_x"][0].cpu(),
                            "err_pre": {L: e[0].cpu() for L, e in a["err_pre"].items()},
                            "err_suf": {L: e[0].cpu() for L, e in a["err_suf"].items()},
                            "te_pre": {L: t[0].cpu() for L, t in a["te_pre"].items()},
                            "te_suf": {L: t[0].cpu() for L, t in a["te_suf"].items()},
                        }
                        att[tname][vn] = a
                        s_in = float(a["in_prefix"].abs().sum() + a["in_x"].abs().sum())
                        s_ep = float(sum(e.abs().sum() for e in a["err_pre"].values()))
                        s_es = float(sum(e.abs().sum() for e in a["err_suf"].values()))
                        s_fp = float(sum(t.abs().sum() for t in a["te_pre"].values()))
                        s_fs = float(sum(t.abs().sum() for t in a["te_suf"].values()))
                        leaves = float(a["in_prefix"].sum() + a["in_x"].sum()
                                       + sum(e.sum() for e in a["err_pre"].values())
                                       + sum(e.sum() for e in a["err_suf"].values()))
                        tot = s_in + s_ep + s_es + s_fp + s_fs
                        rows_ex.append(dict(base, target=tname, variant=vn, J=a["J"], J_orig=float(fn(vk)),
                                            exact=a["exact"], resid_rel=abs(a["J"] - a["b_eff"] - leaves)
                                            / max(s_in + s_ep + s_es, 1e-12)))
                        rows_comp.append(dict(base, target=tname, variant=vn, feat_pre=s_fp / tot,
                                              feat_suf=s_fs / tot, err_pre=s_ep / tot, err_suf=s_es / tot,
                                              inputs=s_in / tot))
                        if vn == "full":  # VLM diagnosis: by token group
                            ep_pos = sum(e.abs() for e in a["err_pre"].values())  # (Lp,) Σ_L |c|
                            fp_pos = sum(t.abs().sum(-1) for t in a["te_pre"].values())
                            en_pos = sum(tf.pre_err[L][0].pow(2).sum(-1).cpu() for L in tf.pre_err)
                            for g, gname in enumerate(GROUPS):
                                sel = (grp == g) & valid
                                if sel.any():
                                    rows_grp.append(dict(base, target=tname, group=gname, n_tok=int(sel.sum()),
                                                         err_eff=float(ep_pos[sel].sum()),
                                                         feat_eff=float(fp_pos[sel].sum()),
                                                         err_energy=float(en_pos[sel].sum())))

                # ---------------- node selection per target and stream
                sel_nodes: dict[tuple, list[tuple[str, str]]] = {}  # node -> [(target, sel)]
                for tname, _, _ in tgts:
                    a = att[tname]["full"]
                    for stream, te_d in (("pre", a["te_pre"]), ("suf", a["te_suf"])):
                        cand = []
                        for L, te in te_d.items():
                            flat = te.abs().flatten()
                            vals, ii = flat.topk(min(1000, flat.numel()))
                            cand += [(float(v_), L, int(i_) // te.shape[-1], int(i_) % te.shape[-1])
                                     for v_, i_ in zip(vals, ii, strict=True) if v_ > 0]
                        cand.sort(key=lambda r: -r[0])
                        cand = cand[:1000]
                        top = cand[: args.top]
                        pool = cand[args.top :]
                        mid = [pool[i] for i in rng.choice(len(pool), min(args.n_mid, len(pool)), replace=False)]
                        for sel, grp_nodes in (("top", top), ("mid", mid)):
                            for _, L, pos, slot in grp_nodes:
                                sel_nodes.setdefault((stream, L, pos, slot), []).append((tname, sel))

                def node_edit(nodes: list[tuple]) -> dict:
                    by_key: dict[tuple, list] = {}
                    for stream, L, pos, slot in nodes:
                        if stream == "pre":
                            act, fid = tf.pre_act[L][0, pos, slot], tf.pre_idx[L][0, pos, slot]
                            dec, key = tc_pre[L].W_dec[fid], ("pre", None, L)
                        else:
                            act, fid = tf.suf_act[(k, L)][0, pos, slot], tf.suf_idx[(k, L)][0, pos, slot]
                            dec, key = tc_suf[L].W_dec[fid], ("suf", k, L)
                        by_key.setdefault(key, []).append((pos, float(act), dec))

                    def mk(items: list) -> Any:
                        def f(y: Any) -> Any:
                            y = y.clone()
                            for pos, act, dec in items:
                                y[:, pos] = y[:, pos] - act * dec.to(y.device)
                            return y

                        return f

                    return {key: mk(items) for key, items in by_key.items()}

                def dv_of(edit: dict) -> Any:
                    with torch.no_grad():
                        return (step_from(parts, fz, k, fz.x[k], edit)[0] - vk).cpu()

                # ---------------- single-node ablations (each once, all targets read off)
                for node, uses in sel_nodes.items():
                    stream, L, pos, slot = node
                    dv = dv_of(node_edit([node]))
                    fid = int((tf.pre_idx[L][0, pos, slot] if stream == "pre" else tf.suf_idx[(k, L)][0, pos, slot]))
                    act = float(tf.pre_act[L][0, pos, slot] if stream == "pre" else tf.suf_act[(k, L)][0, pos, slot])
                    for tname, sel in uses:
                        fn = next(f for n, _, f in tgts if n == tname)
                        row = dict(base, target=tname, sel=sel, stream=stream, layer=L, pos=pos, slot=slot,
                                   group=GROUPS[min(pos // 256, 3)] if stream == "pre" else "action",
                                   feature=fid, act=act, actual=float(fn(dv)))
                        for vn in variants:
                            te_d = att[tname][vn]["te_pre" if stream == "pre" else "te_suf"]
                            row[f"pred_{vn}"] = -float(te_d[L][pos, slot])
                        rows_node.append(row)

                # ---------------- joint ablations: top-n per stream and both
                for tname, _, fn in tgts:
                    tops = {}
                    for r in [r for r in rows_node if r["obs"] == oi and r["k"] == k and r["target"] == tname
                              and r["sel"] == "top"]:
                        tops.setdefault(r["stream"], []).append((abs(r["pred_full"]), r))
                    sets = {s: [r for _, r in sorted(v, key=lambda x: -x[0])[: args.n_joint]] for s, v in tops.items()}
                    sets["both"] = sets.get("pre", []) + sets.get("suf", [])
                    for sname, rs in sets.items():
                        if not rs:
                            continue
                        dv = dv_of(node_edit([(r["stream"], r["layer"], r["pos"], r["slot"]) for r in rs]))
                        rows_joint.append(dict(base, target=tname, set=sname, n=len(rs), actual=float(fn(dv)),
                                               pred_sum=sum(r["pred_full"] for r in rs),
                                               actual_sum_single=sum(r["actual"] for r in rs)))

                # ---------------- VLM error ablation in the original model (y → y − ε)
                def err_edit(layers: list[int], mask: Any) -> dict:
                    def mk(L: int) -> Any:
                        def f(y: Any) -> Any:
                            e = tf.pre_err[L].to(y.device) * mask.to(y.device)[None, :, None]
                            return y - e

                        return f

                    return {("pre", None, L): mk(L) for L in layers}

                specs = [(f"L{L:02d}", [L], valid) for L in range(17)]
                specs += [(f"grp:{g}", list(range(17)), (grp == gi) & valid) for gi, g in enumerate(GROUPS)
                          if ((grp == gi) & valid).any()]
                specs.append(("all", list(range(17)), valid))
                for name, layers, mask in specs:
                    dv = dv_of(err_edit(layers, mask.float()))
                    rel = float(dv[:, :7].norm() / vk[:, :7].norm().cpu())
                    for tname, _, fn in tgts:
                        c = att[tname]["full"]["err_pre"]
                        pred = -float(sum((c[L] * mask.float()).sum() for L in layers))
                        rows_err.append(dict(base, spec=name, target=tname, actual=float(fn(dv)), pred=pred,
                                             rel_v=rel))
                log(f"obs {oi} ep{ep} k{k}: {len(sel_nodes)} nodes ({time.time() - t0:.0f}s)")

        def save(rows: list, name: str) -> Any:
            df = pd.DataFrame(rows)
            df.to_csv(out / f"{name}.csv", index=False)
            return df

        ex, comp, nodes = save(rows_ex, "exactness"), save(rows_comp, "composition"), save(rows_node, "interventions")
        joint, errd, grpd = save(rows_joint, "joint"), save(rows_err, "vlm_error_ablation"), save(rows_grp, "vlm_groups")
        summarize(out, ex, comp, nodes, joint, errd, grpd, log)
    (out / "run.json").write_text(json.dumps(dict(args=vars(args), obs_episodes=obs_eps, wall_s=time.time() - t0,
                                                  model={k: str(v) for k, v in m.items()}), indent=1, default=str))


def summarize(out: Path, ex: Any, comp: Any, nodes: Any, joint: Any, errd: Any, grpd: Any, log: Any) -> None:
    import pandas as pd

    rng = np.random.default_rng(0)
    log("exactness (max)\n" + ex.groupby("variant")[["exact", "resid_rel"]].max().to_string())
    log("composition (mean, full)\n" + comp[comp.variant == "full"].groupby("k")[
        ["feat_pre", "feat_suf", "err_pre", "err_suf", "inputs"]].mean().round(3).to_string())
    summ = []
    for (oi, k, tname, stream, sel), g in nodes.groupby(["obs", "k", "target", "stream", "sel"]):
        for vn in ("full", "frozen"):
            p, a = g[f"pred_{vn}"].to_numpy(), g["actual"].to_numpy()
            summ.append(dict(obs=oi, k=k, target=tname, dim=tname.split("@")[0], pos=tname.split("@")[1],
                             stream=stream, sel=sel, variant=vn, n=len(g),
                             spearman_abs=spearman(np.abs(p), np.abs(a)),
                             pearson=float(np.corrcoef(p, a)[0, 1]) if len(g) > 2 else float("nan"),
                             sign=float(np.mean(np.sign(p) == np.sign(a))),
                             ratio_med=float(np.median(np.abs(a) / np.clip(np.abs(p), 1e-12, None)))))
    sm = pd.DataFrame(summ)
    sm.to_csv(out / "intervention_summary.csv", index=False)

    gate = []
    for (stream, sel, k, vn), g in sm.groupby(["stream", "sel", "k", "variant"]):
        per_obs = g.groupby("obs").spearman_abs.median().to_numpy()
        boots = [np.median(rng.choice(per_obs, len(per_obs))) for _ in range(2000)]
        gate.append(dict(stream=stream, sel=sel, k=k, variant=vn, n=len(g),
                         spearman_med=float(g.spearman_abs.median()),
                         ci_lo=float(np.quantile(boots, 0.025)), ci_hi=float(np.quantile(boots, 0.975)),
                         frac_ge_05=float((g.spearman_abs >= 0.5).mean()), pearson_med=float(g.pearson.median()),
                         sign_med=float(g.sign.median()), ratio_med=float(g.ratio_med.median()),
                         passed=bool(g.spearman_abs.median() >= 0.5) if sel == "top" else None))
    gt = pd.DataFrame(gate)
    gt.to_csv(out / "gate.csv", index=False)
    log("gate (median over obs × target; CI = bootstrap over obs)\n" + gt.round(3).to_string(index=False))
    by_t = sm[(sm.variant == "full") & (sm.sel == "top")].pivot_table(
        index=["stream", "dim"], columns=["k", "pos"], values="spearman_abs", aggfunc="median")
    by_t.to_csv(out / "spearman_by_target.csv")
    log("top Spearman by target (full)\n" + by_t.round(2).to_string())

    joint["ratio"] = joint.actual / joint.pred_sum.where(joint.pred_sum.abs() > 1e-12)
    joint["sign"] = np.sign(joint.actual) == np.sign(joint.pred_sum)
    jt = joint.groupby(["set", "k"]).agg(ratio_med=("ratio", "median"), sign=("sign", "mean"),
                                         corr=("actual", lambda s: float(np.corrcoef(
                                             s, joint.loc[s.index, "pred_sum"])[0, 1]))).round(3)
    log("joint top-n ablation vs Σ predicted\n" + jt.to_string())

    ed = errd.groupby(["spec", "k"]).agg(rel_v=("rel_v", "median"), act_abs=("actual", lambda s: s.abs().median()),
                                         corr=("actual", lambda s: float(np.corrcoef(
                                             s, errd.loc[s.index, "pred"])[0, 1]))).round(4)
    ed.to_csv(out / "vlm_error_ablation_summary.csv")
    log("VLM error ablation (original model, y → y − ε)\n" + ed.to_string())
    gs = grpd.groupby("group")[["n_tok", "err_eff", "feat_eff", "err_energy"]].sum()
    gs = gs.assign(err_eff_share=gs.err_eff / gs.err_eff.sum(), energy_share=gs.err_energy / gs.err_energy.sum(),
                   feat_eff_share=gs.feat_eff / gs.feat_eff.sum())
    gs.to_csv(out / "vlm_groups_summary.csv")
    log("VLM token groups: error energy vs error effect\n" + gs.round(3).to_string())
    vs = nodes[nodes.stream == "pre"].groupby(["sel", "group"]).size()
    log("VLM nodes by token group\n" + vs.to_string())


if __name__ == "__main__":
    main()
