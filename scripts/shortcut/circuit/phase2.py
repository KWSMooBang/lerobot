"""Circuit tracing phase 2 on π0.5 (pi05lib): faithfulness gate of the transcoder LRM.

Observations: held-out episodes of the transcoder training (T049 eval set), `--per-suite` per suite, one
mid-episode frame each. Targets: v_k[pos 0, gripper] and v_k[pos 0, z], k ∈ `--steps`. Norm: NormLin("full")
(T047); the standard frozen norm is computed alongside for comparison.

  G1 exactness: transcoder LRM with the actual leaves reproduces v_k (fp32, ≤ 1e-3), conservation
     |J − b_eff − Σ leaves| / Σ|leaves| ≤ 1e-4 (leaves = prefix inputs, x_t, error nodes)
  G2 composition: share of Σ|effect| held by features / error nodes / inputs
  G3 intervention (the gate): remove one feature (a_v · W_dec[v] at its position) in the ORIGINAL fp32 π0.5
     (all nonlinearities live) and measure |ΔJ|; Spearman with the predicted |TE_v| over the top-30 nodes
     (gate ≥ 0.5) and over 30 nodes drawn from ranks 31–1000
  G4 full replacement (open-loop): every MLP → transcoder (no error) inside the original model; action chunk
     error and per-step velocity cosine vs the original, on all eval frames, for VLM-only / AE-only / all

Usage: PYTHONPATH=src <venv>/bin/python scripts/shortcut/circuit/phase2.py --gpu 1 --out <dir>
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

GRIP, ZDIM = 6, 2
TC_ROOT = "/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase1/full"


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = a.argsort().argsort(), b.argsort().argsort()
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=1, help="model GPU")
    ap.add_argument("--tc-gpu", type=int, default=2, help="transcoder GPU")
    ap.add_argument("--model", default="pi05lib")
    ap.add_argument("--tc-root", default=TC_ROOT)
    ap.add_argument("--per-suite", type=int, default=2)
    ap.add_argument("--steps", default="0,9")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--n-mid", type=int, default=30)
    ap.add_argument("--skip-open-loop", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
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
            picks.append(int(ii[len(ii) // 2]))

        model = policy.model
        model.to(torch.float32)
        model.paligemma_with_expert.precision = torch.float32
        model.requires_grad_(False)
        parts = Parts.from_model(model)
        tc_pre, tc_suf = load_transcoders(Path(args.tc_root), "cuda:1")
        cfg = policy.config
        log(f"obs episodes {obs_eps}; transcoders loaded")

        def prep(batch: Any) -> tuple[Any, ...]:
            obs = pre(batch)
            images, img_masks = policy._preprocess_images(obs)
            tokens = obs["observation.language.tokens"]
            masks = obs["observation.language.attention_mask"]
            return images, img_masks, tokens, masks

        exact_rows, comp_rows, int_rows = [], [], []
        variants = {"full": NormLin("full"), "frozen": NormLin("frozen")}
        for oi, idx in enumerate(picks):
            batch = next(iter(DataLoader(Subset(ds, [idx]), batch_size=1)))
            ep, fr = int(batch["episode_index"][0]), int(batch["frame_index"][0])
            noise = noise_for(np.array([ep]), np.array([fr]), (cfg.chunk_size, cfg.max_action_dim), 0).cuda()
            with torch.no_grad():
                images, img_masks, tokens, masks = prep(batch)
                pe, ppad, patt = model.embed_prefix(images, img_masks, tokens, masks)
            fz = trace_forward(parts, pe, ppad, patt, noise)
            tf = freeze_tc(parts, fz, tc_pre, tc_suf, steps)
            for k in steps:
                for tname, dim in (("grip", GRIP), ("z", ZDIM)):
                    fn = lambda v, dim=dim: v[0, 0, dim]  # noqa: E731
                    att = {vn: attribute_tc(parts, fz, tf, tc_pre, tc_suf, k, fn, nl) for vn, nl in variants.items()}
                    base = dict(obs=oi, ep=ep, frame=fr, suite=table.loc[ep, "suite"], k=k, target=tname)
                    j_orig = float(fz.v[k][0, 0, dim])
                    for vn, a in att.items():
                        leaves = float(a["in_prefix"].sum() + a["in_x"].sum()
                                       + sum(e.sum() for e in a["err_pre"].values())
                                       + sum(e.sum() for e in a["err_suf"].values()))
                        s_in = float(a["in_prefix"].abs().sum() + a["in_x"].abs().sum())
                        s_err = float(sum(e.abs().sum() for e in [*a["err_pre"].values(), *a["err_suf"].values()]))
                        s_fp = float(sum(t.abs().sum() for t in a["te_pre"].values()))
                        s_fs = float(sum(t.abs().sum() for t in a["te_suf"].values()))
                        s_ep = float(sum(e.abs().sum() for e in a["err_pre"].values()))
                        tot = s_in + s_err + s_fp + s_fs
                        exact_rows.append(dict(base, variant=vn, J_orig=j_orig, J=a["J"],
                                               exact=float((a["v"] - fz.v[k]).abs().max()), b_eff=a["b_eff"],
                                               resid_rel=abs(a["J"] - a["b_eff"] - leaves)
                                               / max(s_in + s_err, 1e-12)))
                        comp_rows.append(dict(base, variant=vn, feat_pre=s_fp / tot, feat_suf=s_fs / tot,
                                              err=s_err / tot, err_pre=s_ep / tot, inputs=s_in / tot))
                    # ---- candidate nodes from the "full" attribution
                    a = att["full"]
                    nodes = []  # (te, stream, layer, pos, slot)
                    for stream, te_d in (("pre", a["te_pre"]), ("suf", a["te_suf"])):
                        for L, te in te_d.items():
                            flat = te[0].abs().flatten()
                            kk = min(1000, flat.numel())
                            vals, ii = flat.topk(kk)
                            for v_, i_ in zip(vals.tolist(), ii.tolist(), strict=True):
                                if v_ > 0:
                                    nodes.append((v_, stream, L, i_ // te.shape[-1], i_ % te.shape[-1]))
                    nodes.sort(key=lambda r: -r[0])
                    top = nodes[: args.top]
                    mid_pool = nodes[args.top : 1000]
                    mid = [mid_pool[i] for i in rng.choice(len(mid_pool), min(args.n_mid, len(mid_pool)), replace=False)]
                    for sel, group in (("top", top), ("mid", mid)):
                        for rank_te, stream, L, pos, slot in group:
                            if stream == "pre":
                                act = float(tf.pre_act[L][0, pos, slot])
                                fid = int(tf.pre_idx[L][0, pos, slot])
                                dec = tc_pre[L].W_dec[fid]
                                key = ("pre", None, L)
                            else:
                                act = float(tf.suf_act[(k, L)][0, pos, slot])
                                fid = int(tf.suf_idx[(k, L)][0, pos, slot])
                                dec = tc_suf[L].W_dec[fid]
                                key = ("suf", k, L)

                            def ablate(y: Any, pos: int = pos, act: float = act, dec: Any = dec) -> Any:
                                y = y.clone()
                                y[:, pos] = y[:, pos] - act * dec.to(y.device)
                                return y

                            v_abl = step_from(parts, fz, k, fz.x[k], {key: ablate})
                            d_act = float(v_abl[0, 0, dim]) - j_orig
                            row = dict(base, sel=sel, stream=stream, layer=L, pos=pos, feature=fid, act=act,
                                       actual=d_act)
                            for vn, av in att.items():
                                te_d = av["te_pre"] if stream == "pre" else av["te_suf"]
                                row[f"pred_{vn}"] = -float(te_d[L][0, pos, slot])
                            int_rows.append(row)
                    log(f"obs {oi} ep{ep} k{k} {tname}: done ({time.time() - t0:.0f}s)")

        ex, comp, itv = pd.DataFrame(exact_rows), pd.DataFrame(comp_rows), pd.DataFrame(int_rows)
        ex.to_csv(out / "exactness.csv", index=False)
        comp.to_csv(out / "composition.csv", index=False)
        itv.to_csv(out / "interventions.csv", index=False)
        summ = []
        for (oi, k, tname, sel), g in itv.groupby(["obs", "k", "target", "sel"]):
            for vn in variants:
                summ.append(dict(obs=oi, k=k, target=tname, sel=sel, variant=vn,
                                 spearman_abs=spearman(g[f"pred_{vn}"].abs().to_numpy(), g["actual"].abs().to_numpy()),
                                 pearson=float(np.corrcoef(g[f"pred_{vn}"], g["actual"])[0, 1]),
                                 sign=float(np.mean(np.sign(g[f"pred_{vn}"]) == np.sign(g["actual"]))),
                                 ratio_med=float(np.median(g["actual"].abs() / g[f"pred_{vn}"].abs().clip(1e-12)))))
        sm = pd.DataFrame(summ)
        sm.to_csv(out / "intervention_summary.csv", index=False)
        log("exactness\n" + ex.groupby("variant")[["exact", "resid_rel"]].max().to_string())
        log("composition (mean)\n" + comp.groupby(["variant", "k"])[["feat_pre", "feat_suf", "err", "err_pre", "inputs"]].mean().round(3).to_string())
        log("intervention (median over obs×target)\n" + sm.groupby(["variant", "sel", "k"])[["spearman_abs", "pearson", "sign", "ratio_med"]].median().round(3).to_string())

        # ---- G4: full replacement, open-loop, all eval frames
        if not args.skip_open_loop:
            st: dict[str, Any] = {}
            pwe = model.paligemma_with_expert
            lm_layers, ae_layers = pwe.paligemma.model.language_model.layers, pwe.gemma_expert.model.layers
            n_steps = model.config.num_inference_steps

            def mk_hook(tc: Any, stream: str, L: int) -> Any:
                def hook(_m: Any, inp: tuple, out_: Any) -> Any:
                    x = inp[0]
                    b, n, d = x.shape
                    t = None
                    if stream == "suf":
                        t = torch.full((b * n,), 1.0 - st["k"][L] / n_steps, device="cuda:1")
                        st["k"][L] += 1
                    y = tc(x.reshape(-1, d).float().to("cuda:1"), t)
                    return y.reshape(b, n, -1).to(out_.device, out_.dtype)

                return hook

            orig_embed = model.embed_prefix

            def embed_wrapped(*a_: Any, **kw: Any) -> Any:
                st["k"] = {L: 0 for L in range(18)}
                return orig_embed(*a_, **kw)

            model.embed_prefix = embed_wrapped
            vs: list[Any] = []
            hv = parts.action_out_proj.register_forward_hook(lambda _m, _i, o: vs.append(o.detach()))
            frames = cols.groupby("episode_index").apply(
                lambda g: g.index.to_numpy()[np.linspace(0, len(g) - 1, 10).round().astype(int)].tolist()).sum()
            dl = DataLoader(Subset(ds, frames), batch_size=8, num_workers=8)
            configs = {"none": [], "vlm": [("pre", L) for L in range(17)], "ae": [("suf", L) for L in range(18)]}
            configs["all"] = configs["vlm"] + configs["ae"]
            res: dict[str, dict[str, list]] = {c: {"a": [], "v": []} for c in configs}
            for batch in dl:
                ep_ = batch["episode_index"].numpy()
                fr_ = batch["frame_index"].numpy()
                noise = noise_for(ep_, fr_, (cfg.chunk_size, cfg.max_action_dim), 0).cuda()
                with torch.no_grad():
                    images, img_masks, tokens, masks = prep(batch)
                    for cname, layers in configs.items():
                        hs = [(lm_layers[L] if s == "pre" else ae_layers[L]).mlp.register_forward_hook(
                            mk_hook(tc_pre[L] if s == "pre" else tc_suf[L], s, L)) for s, L in layers]
                        vs.clear()
                        a_ = model.sample_actions(images, img_masks, tokens, masks, noise=noise)
                        for h_ in hs:
                            h_.remove()
                        res[cname]["a"].append(a_[:, :, :7].cpu())
                        res[cname]["v"].append(torch.stack(vs, 1)[:, :, :, :7].cpu())  # (B, 10, 50, 7)
            hv.remove()
            model.embed_prefix = orig_embed
            A = {c: torch.cat(r["a"]) for c, r in res.items()}
            V = {c: torch.cat(r["v"]) for c, r in res.items()}
            ol = []
            for c in configs:
                if c == "none":
                    continue
                da = A[c] - A["none"]
                cos_a = torch.nn.functional.cosine_similarity(A[c].flatten(1), A["none"].flatten(1), dim=1)
                cos_v = torch.nn.functional.cosine_similarity(V[c].flatten(2), V["none"].flatten(2), dim=2)  # (N,10)
                grip_sign = (torch.sign(A[c][:, 0, GRIP]) == torch.sign(A["none"][:, 0, GRIP])).float().mean()
                row = dict(config=c, n=int(da.shape[0]),
                           rel_err=float((da.flatten(1).norm(dim=1) / A["none"].flatten(1).norm(dim=1)).median()),
                           mae=float(da.abs().mean()), cos_action_med=float(cos_a.median()),
                           cos_action_p10=float(cos_a.quantile(0.1)), grip_sign_first=float(grip_sign))
                for kk in range(cos_v.shape[1]):
                    row[f"cos_v{kk}"] = float(cos_v[:, kk].median())
                ol.append(row)
            old = pd.DataFrame(ol)
            old.to_csv(out / "open_loop.csv", index=False)
            log("open-loop full replacement\n" + old.round(4).to_string(index=False))
    (out / "run.json").write_text(json.dumps(dict(args=vars(args), obs_episodes=obs_eps, wall_s=time.time() - t0,
                                                  model={k: str(v) for k, v in m.items()}), indent=1, default=str))


if __name__ == "__main__":
    main()
