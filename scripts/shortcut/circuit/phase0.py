"""Circuit tracing phase 0 on π0.5 (pi05lib): the local replacement model (LRM) is exact.

Checks (PASS/FAIL, all fp32, per observation):
  C1  our re-implemented forward == lerobot `sample_actions` (fp32 model), max |Δ action| ≤ 1e-4
  C2  LRM with the actual leaves == original: single step v_k (every k) and the unrolled 10-step action, ≤ 1e-4
  C3  conservation J − b_eff = Σ attributions, |residual| ≤ 1e-4 · Σ|A| for every target
  C4  structure: padded prefix positions (empty camera, text padding) get exactly 0 attribution;
      action-side targets reach the prefix leaves (cross-expert V path works)
Informational (no gate):
  * bf16 production action vs fp32 action (what fp32 analysis changes)
  * group shares of |A| per step for the gripper velocity (MLP-output level, not features; CS5 preview)
  * linearity of the frozen model: predicted ΔJ from A vs ΔJ in the original π0.5 when one MLP-output node
    (layer × token group) is scaled by α ∈ {0, 0.9}; Spearman / Pearson (phase-2 faithfulness preview)

Usage (GPU 1 in the shared container):
  PYTHONPATH=src <venv>/bin/python scripts/shortcut/circuit/phase0.py --gpu 1 --out <dir>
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

TOL_C1 = 1e-4
TOL_C2 = 1e-4
TOL_C3 = 1e-4
GRIP, ZDIM = 6, 2  # LIBERO action: x y z rx ry rz gripper (normalized space)


def text_groups(tokenizer: Any, ids: list[int], valid: list[bool]) -> list[str]:
    """instr / state / other for each text position ('pad' where masked)."""
    toks = [tokenizer.decode([i]) for i in ids]
    out, mode = [], "other"
    for t, ok in zip(toks, valid, strict=True):
        if not ok:
            out.append("pad")
            continue
        s = t.strip()
        if s.startswith("Task"):
            mode = "instr_head"
        elif s.startswith("State"):
            mode = "state"
        elif s.startswith("Action") or ";" in s:
            mode = "other"
        out.append("instr" if mode == "instr_head" else mode)
    return out


def prefix_groups(n_img: int, img_valid: list[bool], tgroups: list[str]) -> np.ndarray:
    g = []
    for c, ok in enumerate(img_valid):
        g += [f"cam{c + 1}" if ok else "pad"] * n_img
    return np.array(g + tgroups)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = a.argsort().argsort(), b.argsort().argsort()
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="pi05lib")
    ap.add_argument("--episodes", default="379,807,1261")
    ap.add_argument("--frames", default="0,60")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--linearity-obs", type=int, default=3, help="observations used for the linearity check")
    ap.add_argument("--out-root", default=os.environ.get("SC_OUT_ROOT", "/outputs/VLA-shortcut-exps"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import torch
    from collect import dataset_source, gpu_lock, noise_for, resolve_model
    from lrm import Leaves, Parts, attribute, lrm_forward, step_from, total_effects, trace_forward
    from torch.utils.data import DataLoader, Subset

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    t_start = time.time()
    res: dict[str, Any] = {"args": vars(args), "obs": []}
    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)  # GPU 1: explicit instruction for this task
        from common import load_policy

        m = resolve_model(args.model, Path(args.out_root))
        policy, pre, _post, _ep, _epo, tokenizer, _meta = load_policy(
            "pi05", m["ckpt"], "libero_spatial", 10, "cuda", m["adapter"]
        )
        res["model"] = {k: str(v) for k, v in m.items()}
        res["gpu"] = torch.cuda.get_device_name(0)
        eps = [int(x) for x in args.episodes.split(",")]
        frames = [int(x) for x in args.frames.split(",")]
        repo, root, rev = dataset_source(Path(args.out_root))
        ds = LeRobotDataset(repo, root=root, revision=rev, episodes=eps)
        cols = ds.hf_dataset.select_columns(["episode_index", "frame_index"]).to_pandas()
        sel = cols[cols["frame_index"].isin(frames)].sort_values(["episode_index", "frame_index"])
        picks = sel.index.tolist()
        cfg = policy.config
        obs_list = []
        for idx in picks:
            batch = next(iter(DataLoader(Subset(ds, [idx]), batch_size=1)))
            obs = pre(batch)
            noise = noise_for(
                batch["episode_index"].numpy(), batch["frame_index"].numpy(), (cfg.chunk_size, cfg.max_action_dim), 0
            ).cuda()
            with torch.inference_mode():
                a_bf16 = policy.predict_action_chunk(obs, noise=noise).float().cpu()
            obs_list.append(
                {
                    "episode": int(batch["episode_index"][0]),
                    "frame": int(batch["frame_index"][0]),
                    "task": batch["task"][0],
                    "obs": obs,
                    "noise": noise,
                    "a_bf16": a_bf16,
                }
            )
        # ---- fp32 for everything below
        model = policy.model
        model.to(torch.float32)
        model.paligemma_with_expert.precision = torch.float32
        model.requires_grad_(False)  # gradients only w.r.t. the LRM leaves, never the weights
        parts = Parts.from_model(model)
        n_layers = len(parts.lm.layers)
        print(f"[phase0] {len(obs_list)} observations, fp32 model on {res['gpu']}", flush=True)

        share_rows, lin_rows = [], []
        for oi, o in enumerate(obs_list):
            r: dict[str, Any] = {k: o[k] for k in ("episode", "frame", "task")}
            obs, noise = o["obs"], o["noise"]
            with torch.no_grad():
                images, img_masks = policy._preprocess_images(obs)
                tokens = obs["observation.language.tokens"]
                masks = obs["observation.language.attention_mask"]
                pe, ppad, patt = model.embed_prefix(images, img_masks, tokens, masks)
                ref = model.sample_actions(images, img_masks, tokens, masks, noise=noise)  # lerobot, fp32
            fz = trace_forward(parts, pe, ppad, patt, noise)
            d1 = float((fz.action - ref).abs().max())
            r["C1_max_abs_diff"] = d1
            r["C1"] = d1 <= TOL_C1
            r["bf16_vs_fp32_max_abs"] = float((o["a_bf16"] - ref[:, :, : o["a_bf16"].shape[-1]].cpu()).abs().max())
            r["action_absmax"] = float(ref.abs().max())

            # ---- C2: LRM with the actual leaves reproduces the original
            c2 = []
            with torch.no_grad():
                for k in range(parts.num_steps):
                    lv = Leaves.actual(fz, [k], fz.x[k])
                    v = lrm_forward(parts, fz, lv, [k])[k]
                    c2.append(float((v - fz.v[k]).abs().max()))
                allk = list(range(parts.num_steps))
                xa = lrm_forward(parts, fz, Leaves.actual(fz, allk, fz.x[0]), allk)[-1]
                c2_unrolled = float((xa - fz.action).abs().max())
            r["C2_step_max_abs"] = max(c2)
            r["C2_unrolled_max_abs"] = c2_unrolled
            r["C2"] = max(c2) <= TOL_C2 and c2_unrolled <= TOL_C2

            # ---- groups of prefix positions
            img_valid = [bool(mk[0]) for mk in img_masks]
            n_img = (pe.shape[1] - tokens.shape[1]) // len(images)
            tg = text_groups(tokenizer, tokens[0].tolist(), masks[0].bool().tolist())
            groups = prefix_groups(n_img, img_valid, tg)
            assert len(groups) == pe.shape[1]
            pad_pos = ~ppad[0].cpu().numpy()
            r["prefix_groups"] = {g: int((groups == g).sum()) for g in np.unique(groups)}
            r["pad_matches_mask"] = bool(np.array_equal(pad_pos, groups == "pad"))

            # ---- C3 / C4 targets
            targets = {f"v{k}_grip": ([k], fz.x[k], (lambda out, k=k: out[k][0, 0, GRIP])) for k in range(10)}
            targets["v0_z"] = ([0], fz.x[0], lambda out: out[0][0, 0, ZDIM])
            targets["v9_z"] = ([9], fz.x[9], lambda out: out[9][0, 0, ZDIM])
            targets["a_grip_unrolled"] = (allk, fz.x[0], lambda out: out[-1][0, 0, GRIP])
            targets["a_z_unrolled"] = (allk, fz.x[0], lambda out: out[-1][0, 0, ZDIM])
            r["targets"] = {}
            attrs = {}
            for name, (steps, xin, fn) in targets.items():
                A = attribute(parts, fz, steps, xin, fn)
                attrs[name] = A
                J, b, s = float(A["J"]), float(A["b_eff"]), float(A["sum_A"])
                absA = float(
                    A["prefix_in"].abs().sum()
                    + A["pre_mlp"].abs().sum()
                    + A["x_in"].abs().sum()
                    + sum(x.abs().sum() for x in A["suf_mlp"].values())
                )
                resid = J - b - s
                pad_A = float(
                    A["prefix_in"][0, torch.from_numpy(pad_pos).cuda()].abs().sum()
                    + A["pre_mlp"][0][:, torch.from_numpy(pad_pos).cuda()].abs().sum()
                )
                pre_abs = float(A["prefix_in"].abs().sum() + A["pre_mlp"].abs().sum())
                orig_J = float(fn({**{k: fz.v[k] for k in steps}, -1: fz.action}))
                r["targets"][name] = {
                    "J": J,
                    "J_orig": orig_J,
                    "b_eff": b,
                    "sum_A": s,
                    "sum_absA": absA,
                    "residual": resid,
                    "rel_residual": abs(resid) / max(absA, 1e-12),
                    "pad_absA": pad_A,
                    "prefix_abs_share": pre_abs / max(absA, 1e-12),
                }
                # group shares
                row = {"obs": oi, "target": name}
                pa = (A["prefix_in"][0] + A["pre_mlp"][0].sum(0)).abs().cpu().numpy()  # per position, |Σ layers|
                for g in ["cam1", "cam2", "instr", "state", "other"]:
                    row[g] = float(pa[groups == g].sum()) / absA
                row["x_in"] = float(A["x_in"].abs().sum()) / absA
                row["ae_mlp"] = float(sum(x.abs().sum() for x in A["suf_mlp"].values())) / absA
                share_rows.append(row)
            r["C3_max_rel_residual"] = max(t["rel_residual"] for t in r["targets"].values())
            r["C3"] = r["C3_max_rel_residual"] <= TOL_C3
            r["C4_pad_zero"] = all(t["pad_absA"] == 0.0 for t in r["targets"].values())
            r["C4_prefix_reached"] = all(t["prefix_abs_share"] > 0 for t in r["targets"].values())
            r["C4"] = r["C4_pad_zero"] and r["C4_prefix_reached"] and r["pad_matches_mask"]

            # ---- linearity in the original model (informational)
            if oi < args.linearity_obs:
                t0 = time.time()
                for k in (0, 9):
                    A = attrs[f"v{k}_grip"]
                    J0 = float(fz.v[k][0, 0, GRIP])
                    # live-MLP check: J reproduced, then first-order total effects
                    with torch.no_grad():
                        lv0 = Leaves(
                            fz.prefix_embs, [torch.zeros_like(y) for y in fz.pre_mlp], fz.x[k],
                            {k: [torch.zeros_like(y) for y in fz.suf_mlp[k]]},
                        )
                        r.setdefault("live_mlp_max_abs", 0.0)
                        r["live_mlp_max_abs"] = max(
                            r["live_mlp_max_abs"],
                            float((lrm_forward(parts, fz, lv0, [k], live=True)[k] - fz.v[k]).abs().max()),
                        )
                    TE_pre, TE_suf = total_effects(parts, fz, k, lambda out, k=k: out[k][0, 0, GRIP])
                    nodes = []
                    for li in range(n_layers):
                        for g in ["cam1", "cam2", "instr", "state"]:
                            mask_np = groups == g
                            if mask_np.any():
                                nodes.append(("pre", li, g, torch.from_numpy(mask_np).cuda()))
                        nodes.append(("suf", li, "all", None))
                    for stream, li, g, pmask in nodes:
                        if stream == "pre":
                            a_node = float(A["pre_mlp"][0, li][pmask].sum())
                            te_node = float(TE_pre[0, li][pmask].sum())
                        else:
                            a_node = float(A["suf_mlp"][k][0, li].sum())
                            te_node = float(TE_suf[0, li].sum())
                        for alpha in (0.0, 0.9):
                            if stream == "pre":

                                def fn_edit(y, pmask=pmask, alpha=alpha):
                                    y = y.clone()
                                    y[:, pmask] = y[:, pmask] * alpha
                                    return y

                                edit = {("pre", None, li): fn_edit}
                            else:
                                edit = {("suf", k, li): (lambda y, alpha=alpha: y * alpha)}
                            v_new = step_from(parts, fz, k, fz.x[k], edit)
                            lin_rows.append(
                                {
                                    "obs": oi,
                                    "step": k,
                                    "stream": stream,
                                    "layer": li,
                                    "group": g,
                                    "alpha": alpha,
                                    "pred": (alpha - 1.0) * a_node,
                                    "pred_total": (alpha - 1.0) * te_node,
                                    "actual": float(v_new[0, 0, GRIP]) - J0,
                                }
                            )
                print(f"[phase0] obs {oi} linearity {time.time() - t0:.1f}s", flush=True)
            res["obs"].append(r)
            print(
                f"[phase0] obs {oi} ep{r['episode']} f{r['frame']}: C1 {d1:.2e} C2 {r['C2_step_max_abs']:.2e}/"
                f"{c2_unrolled:.2e} C3 {r['C3_max_rel_residual']:.2e} C4 {r['C4']}",
                flush=True,
            )

    # ---- summaries
    import pandas as pd

    sh = pd.DataFrame(share_rows)
    sh.to_csv(out / "group_shares.csv", index=False)
    lin = pd.DataFrame(lin_rows)
    lin.to_csv(out / "linearity.csv", index=False)
    lin_sum = []
    for (k, alpha), d in (lin.groupby(["step", "alpha"]) if len(lin) else []):
        ac = d["actual"].to_numpy()
        for kind in ("pred", "pred_total"):
            pa = d[kind].to_numpy()
            lin_sum.append(
                {
                    "step": int(k),
                    "alpha": float(alpha),
                    "predictor": "direct (LRM, later MLPs cut)" if kind == "pred" else "total (frozen attn/norm, live MLPs)",
                    "n": len(d),
                    "spearman_abs": spearman(np.abs(pa), np.abs(ac)),
                    "pearson": float(np.corrcoef(pa, ac)[0, 1]),
                    "sign_agree": float(np.mean(np.sign(pa) == np.sign(ac))),
                    "median_rel_err": float(np.median(np.abs(pa - ac) / np.maximum(np.abs(ac), 1e-6))),
                }
            )
    res["linearity"] = lin_sum
    res["shares_mean"] = sh.drop(columns=["obs"]).groupby("target").mean().to_dict(orient="index")
    gates = {c: all(o[c] for o in res["obs"]) for c in ("C1", "C2", "C3", "C4")}
    res["gates"] = gates
    res["pass"] = all(gates.values())
    res["wall_s"] = time.time() - t_start
    (out / "results.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps({"gates": gates, "linearity": lin_sum, "wall_s": res["wall_s"]}, indent=1))
    print("PHASE0", "PASS" if res["pass"] else "FAIL")
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
