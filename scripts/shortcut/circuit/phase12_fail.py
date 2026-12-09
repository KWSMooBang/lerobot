"""Circuit tracing T072: why are some swapped instructions followed and others ignored? (next-step #7)

Closed-loop outcome per swapped instruction comes from the P1 runs (T003: Goal and Spatial × C4 object swap / C5
place swap, 10 inits each; follow = new goal reached, shortcut = original goal, fail = neither). Outcomes are
nearly fixed per instruction (most variants are 10/10 one way), so the unit is the instruction.

For every variant, open-loop on dataset frames of its original task (`--eps` demos × early progress points,
before the first grasp): the prefix runs with the original instruction A and the swapped instruction B, and
actions are sampled from the same noise with the action expert reading A's cache, B's, or hybrids (phase 11:
text positions from B = reading the words directly; image positions from B = instruction written into image
tokens; wrist; wrist layers 12–14; image layers 9–17). Per frame rel = ‖a_B − a_A‖ / ‖a_A‖ and per hybrid the
part of the change it reproduces (proj, abs = proj · rel). Then: do followed and ignored instructions differ in
how much the instruction reaches the image tokens (VLM side) or in how much the action changes given the same
image-token change (action-expert side)?

Usage: python phase12_fail.py --out <dir> --gpu 4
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
import pandas as pd  # noqa: E402
from phase11_listen import HYB, listen_tools  # noqa: E402

RUNS = ("sc-p1-pi05lib-goal-C4", "sc-p1-pi05lib-goal-C5", "sc-p1-pi05lib-spat-C4", "sc-p1-pi05lib-spat-C5")
USE = ("txt", "img", "cam2", "cam2_L12-14", "img_L9-17", "all")


def outcomes(out_root: Path) -> pd.DataFrame:
    rows = []
    for r in RUNS:
        for line in (out_root / "runs" / r / "episodes.jsonl").read_text().splitlines():
            e = json.loads(line)
            cls = "follow" if e["success_new"] else ("shortcut" if e["success_orig"] else "fail")
            rows.append(dict(run=r, suite=e["suite"], condition=r.split("-")[-1], task_id=e["task_id"],
                             variant=e["variant"], instruction=e["instruction"],
                             original=e["original_instruction"], cls=cls))
    df = pd.DataFrame(rows)
    v = df.groupby(["suite", "condition", "task_id", "variant", "instruction", "original"]).cls.value_counts()
    v = v.unstack(fill_value=0).reset_index()
    for c in ("follow", "shortcut", "fail"):
        if c not in v:
            v[c] = 0
    v["n"] = v[["follow", "shortcut", "fail"]].sum(1)
    for c in ("follow", "shortcut", "fail"):
        v[f"{c}_rate"] = v[c] / v["n"]
    v["vid"] = v.suite.str.replace("libero_", "") + "_t" + v.task_id.astype(str) + "_" + v.variant
    return v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=4)
    ap.add_argument("--eps", type=int, default=20, help="demos of the original task per variant")
    ap.add_argument("--progress", default="0.02,0.12,0.25")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="pi05lib")
    ap.add_argument("--out-root", default=os.environ.get("SC_OUT_ROOT", "/outputs/VLA-shortcut-exps"))
    ap.add_argument("--limit-tasks", type=int, default=0, help="smoke: only this many original tasks")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--tag", default="", help="frames_<tag>.csv (summaries use every frames*.csv in --out)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        summarize(out)
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    from collect import dataset_source, episode_table, gpu_lock, resolve_model
    from common import load_policy
    from torch.utils.data import DataLoader, Subset

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    t_start = time.time()
    var = outcomes(Path(args.out_root))
    var.to_csv(out / "variants_outcome.csv", index=False)
    rng = np.random.default_rng(args.seed)
    prog = [float(x) for x in args.progress.split(",")]
    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)  # GPU 4: explicit instruction for this task
        table = episode_table(Path(args.out_root))
        missing = sorted(set(var.original) - set(table.task))
        assert not missing, f"original instructions not in the dataset: {missing}"
        m = resolve_model(args.model, Path(args.out_root))
        policy, pre, *_ = load_policy("pi05", m["ckpt"], "libero_spatial", 10, "cuda", m["adapter"])
        model = policy.model
        prefix, sample, hybrid = listen_tools(policy)
        repo, root, rev = dataset_source(Path(args.out_root))
        ds = LeRobotDataset(repo, root=root, revision=rev)
        cols = ds.hf_dataset.select_columns(["episode_index", "frame_index"]).to_pandas()
        originals = sorted(var.original.unique())
        if args.limit_tasks:
            originals = originals[: args.limit_tasks]
        noise_shape = (model.config.chunk_size, model.config.max_action_dim)
        rows, checks = [], []
        for oi, orig in enumerate(originals):
            vs = var[var.original == orig]
            eps = table.loc[table.task == orig, "episode_index"].to_numpy().copy()
            rng.shuffle(eps)
            picks = []
            for e in eps[: args.eps]:
                ii = cols.index[cols.episode_index == e].to_numpy()
                picks += [int(ii[round(p * (len(ii) - 1))]) for p in prog]
            meta = cols.loc[picks].reset_index().rename(columns={"index": "ds_index"})
            meta = meta.merge(table[["episode_index", "length"]], on="episode_index", how="left")
            meta["progress"] = meta.frame_index / (meta.length - 1).clip(lower=1)
            fi = 0
            for bi, batch in enumerate(DataLoader(Subset(ds, picks), batch_size=args.batch, num_workers=8)):
                nb = len(batch["episode_index"])
                mb = meta.iloc[fi : fi + nb]
                g = torch.Generator(device="cpu").manual_seed(args.seed * 100003 + oi * 1009 + bi)
                noise = torch.randn((nb, *noise_shape), generator=g).cuda()
                noise2 = torch.randn((nb, *noise_shape), generator=g).cuda()

                def ob_with(text: str, b=batch, n=nb) -> dict:
                    b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
                    b2["task"] = [text] * n
                    return pre(b2)

                with torch.inference_mode():
                    assert all(t == orig for t in batch["task"])
                    A = prefix(ob_with(orig))
                    aA = sample(A[0], A[1], noise)
                    aA2 = sample(A[0], A[1], noise2)
                    nA = aA.reshape(nb, -1).norm(dim=1)
                    res = {}
                    for _, v in vs.iterrows():
                        B = prefix(ob_with(v.instruction))
                        aB = sample(B[0], B[1], noise)
                        res[v.vid] = {"B": aB}
                        for h in USE:
                            pad, lay = hybrid(A, B, HYB[h])
                            res[v.vid][h] = sample(pad, lay, noise)
                        checks.append(float((res[v.vid]["all"] - aB).abs().max()))
                for i in range(nb):
                    base = dict(original=orig, episode_index=int(mb.episode_index.iloc[i]),
                                frame_index=int(mb.frame_index.iloc[i]), progress=float(mb.progress.iloc[i]),
                                rel_noise2=float((aA2[i] - aA[i]).norm() / nA[i]))
                    for vid, r in res.items():
                        d = (r["B"][i] - aA[i]).reshape(-1)
                        dd = float(d @ d)
                        row = dict(base, vid=vid, rel=float(d.norm() / nA[i]),
                                   grip_flip=float(((r["B"][i, :, 6] > 0) != (aA[i, :, 6] > 0)).float().mean()))
                        for h in USE:
                            dx = (r[h][i] - aA[i]).reshape(-1)
                            row[f"{h}_proj"] = float(dx @ d) / max(dd, 1e-12)
                            row[f"{h}_rel"] = float(dx.norm() / nA[i])
                        rows.append(row)
                fi += nb
            log(f"task {oi + 1}/{len(originals)} ({len(vs)} variants): {orig}")
        pd.DataFrame(rows).to_csv(out / (f"frames_{args.tag}.csv" if args.tag else "frames.csv"), index=False)
    (out / (f"run_{args.tag}.json" if args.tag else "run.json")).write_text(json.dumps(dict(args=vars(args), rows=len(rows), check_all_eq_B=max(checks),
                                                  wall_s=time.time() - t_start), indent=1))
    print("check all positions from B == B:", max(checks))
    summarize(out)


def summarize(out: Path) -> None:
    from scipy.stats import mannwhitneyu, spearmanr

    df = pd.concat([pd.read_csv(f) for f in sorted(out.glob("frames*.csv"))], ignore_index=True)
    var = pd.read_csv(out / "variants_outcome.csv")
    agg: dict[str, Any] = {"rel": "mean", "rel_noise2": "mean", "grip_flip": "mean"}
    for h in USE:
        df[f"{h}_abs"] = df[f"{h}_proj"] * df.rel
        agg[f"{h}_abs"] = "mean"
    # decision window: C4 swaps the object to pick (decided before the grasp: progress <= 0.3); C5 swaps the
    # place (decided while carrying: progress >= 0.4). per_variant_all.csv uses every frame.
    df = df.merge(var[["vid", "condition"]], on="vid", how="left")
    win = ((df.condition == "C4") & (df.progress <= 0.3)) | ((df.condition == "C5") & (df.progress >= 0.4))
    var.merge(df.groupby("vid").agg(agg).reset_index(), on="vid").to_csv(out / "per_variant_all.csv", index=False)
    if win.all() or not ((df.condition == "C5") & (df.progress >= 0.4)).any():
        win = pd.Series(True, index=df.index)  # only early frames available
    per = df[win].groupby("vid").agg(agg).reset_index()
    per = var.merge(per, on="vid", how="inner")
    per["outcome"] = np.select([per.follow_rate >= 0.5, per.shortcut_rate >= 0.5], ["follow", "shortcut"], "fail")
    # action-expert gain: how much the action changes per unit of image-path change in the wrist/late layers
    per["img_share"] = per.img_abs / per.rel
    per.to_csv(out / "per_variant.csv", index=False)
    meas = ["rel", "img_abs", "txt_abs", "cam2_abs", "cam2_L12-14_abs", "img_L9-17_abs", "img_share", "grip_flip"]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    g = per.groupby(["suite", "outcome"])[meas].mean()
    g["n_var"] = per.groupby(["suite", "outcome"]).size()
    print(g.round(3).to_string())
    g.to_csv(out / "by_outcome.csv")
    srows = []
    for s, gs in list(per.groupby("suite")) + [("all", per)]:
        for mname in meas:
            for target in ("follow_rate", "shortcut_rate"):
                rho, pv = spearmanr(gs[mname], gs[target])
                srows.append(dict(suite=s, measure=mname, target=target, n=len(gs), rho=rho, p=pv))
        f, sc = gs[gs.outcome == "follow"], gs[gs.outcome == "shortcut"]
        for mname in meas:
            if len(f) >= 2 and len(sc) >= 2:
                u = mannwhitneyu(f[mname], sc[mname])
                srows.append(dict(suite=s, measure=mname, target="follow_vs_shortcut_MWU", n=len(f) + len(sc),
                                  rho=float(f[mname].mean() - sc[mname].mean()), p=u.pvalue))
    st = pd.DataFrame(srows)
    st.to_csv(out / "stats.csv", index=False)
    print(st[st.target != "shortcut_rate"].round(3).to_string(index=False))
    print(per.sort_values(["suite", "follow_rate"])[["vid", "instruction", "follow", "shortcut", "fail", "rel",
                                                     "img_abs", "txt_abs", "img_share"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
