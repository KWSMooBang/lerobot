"""Circuit tracing T084 (#19) open-loop: how much of a deployable guidance direction is the oracle direction?

Closed loop (phase24_guide.py) amplifies v_B − v_ref at the wrist-token values of VLM layers 12–14 with
ref = blank instruction or the mean over the suite's training instructions, against T072's oracle ref = A (the
scene's own instruction). Here, on dataset frames of A's task (decision window, as phase12_fail.py), per frame and
pooled over wrist tokens × layers 12–14:
  ratio = ‖d_ref‖ / ‖d_A‖,  beta = ⟨d_ref, d_A⟩ / ‖d_A‖²,  cos = ⟨d_ref, d_A⟩ / (‖d_ref‖ ‖d_A‖)
with d_A = v_B − v_A and d_ref = v_B − v_ref. An α-guided write v_B + (α − 1) d_ref then carries the oracle direction
with effective α_eff = 1 + (α − 1) beta, plus a part orthogonal to it of size (α − 1) ‖d_ref‖ sin.
Actions (same noise): a_B, a_A, and the α = 4 guided caches (oracle, blank, avg, and blank with only its oracle-
direction part); per guided cache g: move = ⟨a_g − a_B, a_A − a_B⟩ / ‖a_A − a_B‖² (< 0 = away from A's action)
and rel = ‖a_g − a_B‖ / ‖a_B‖.

Usage: python phase24_align.py --out <dir> --gpu 0 [--eps 10]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHORTCUT = HERE.parent
for p in (str(HERE), str(SHORTCUT), str(SHORTCUT / "sae"), str(SHORTCUT / "train")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from phase11_listen import listen_tools  # noqa: E402
from phase24_guide import GROUPS, SUITE, instr_set  # noqa: E402

LAYERS = (12, 13, 14)
WRIST = (256, 512)
ALPHA = 4.0


def items() -> list[dict]:
    out = []
    for s, vid, tasks in GROUPS:
        info = {t["task_id"]: t for t in instr_set(SUITE[s])}
        for t in tasks:
            ins = next(w["instruction"] for w in info[t]["swaps"] if w["id"] == vid)
            out.append(dict(suite=SUITE[s], variant=vid, task_id=t, instruction=ins, original=info[t]["original"],
                            condition=vid.split("-")[0]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--eps", type=int, default=10)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="pi05lib")
    ap.add_argument("--out-root", default=os.environ.get("SC_OUT_ROOT", "/outputs/VLA-shortcut-exps"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    from collect import dataset_source, episode_table, gpu_lock, resolve_model
    from common import load_policy
    from torch.utils.data import DataLoader, Subset

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    its = items()
    rows = []
    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)  # GPU 0: explicit instruction for this task
        table = episode_table(Path(args.out_root))
        m = resolve_model(args.model, Path(args.out_root))
        policy, pre, *_ = load_policy("pi05", m["ckpt"], "libero_spatial", 10, "cuda", m["adapter"])
        model = policy.model
        prefix, sample, _ = listen_tools(policy)
        repo, root, rev = dataset_source(Path(args.out_root))
        ds = LeRobotDataset(repo, root=root, revision=rev)
        cols = ds.hf_dataset.select_columns(["episode_index", "frame_index"]).to_pandas()
        noise_shape = (model.config.chunk_size, model.config.max_action_dim)
        for ii, it in enumerate(its):
            # decision window (phase12_fail): C4 picks the object (before the grasp), C5 the place (while carrying)
            prog = (0.02, 0.12, 0.25) if it["condition"] == "C4" else (0.45, 0.6, 0.75)
            eps = table.loc[table.task == it["original"], "episode_index"].to_numpy().copy()
            assert len(eps), it
            rng.shuffle(eps)
            picks = []
            for e in eps[: args.eps]:
                ix = cols.index[cols.episode_index == e].to_numpy()
                picks += [int(ix[round(p * (len(ix) - 1))]) for p in prog]
            avg_src = [t["original"] for t in instr_set(it["suite"])]
            for bi, batch in enumerate(DataLoader(Subset(ds, picks), batch_size=args.batch, num_workers=8)):
                nb = len(batch["episode_index"])
                g = torch.Generator(device="cpu").manual_seed(args.seed * 100003 + ii * 1009 + bi)
                noise = torch.randn((nb, *noise_shape), generator=g).cuda()

                def ob_with(text: str, b: dict = batch, n: int = nb) -> dict:
                    b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
                    b2["task"] = [text] * n
                    return pre(b2)

                with torch.inference_mode():
                    B = prefix(ob_with(it["instruction"]))
                    A = prefix(ob_with(it["original"]))
                    Z = prefix(ob_with(""))
                    vs_avg = {L: 0.0 for L in LAYERS}
                    for s in avg_src:
                        S = prefix(ob_with(s))
                        for L in LAYERS:
                            vs_avg[L] = vs_avg[L] + S[1][L][1].float()
                    vB = {L: B[1][L][1].float() for L in LAYERS}
                    d = {"A": {L: vB[L] - A[1][L][1].float() for L in LAYERS},
                         "blank": {L: vB[L] - Z[1][L][1].float() for L in LAYERS},
                         "avg": {L: vB[L] - vs_avg[L] / len(avg_src) for L in LAYERS}}
                    w0, w1 = WRIST

                    def wr(x: torch.Tensor) -> torch.Tensor:  # (b, heads, Lp, d) -> (b, tokens·heads·d)
                        return x[:, :, w0:w1].reshape(x.shape[0], -1)

                    dA = torch.cat([wr(d["A"][L]) for L in LAYERS], 1)
                    stat = {}
                    for ref in ("blank", "avg"):
                        dr = torch.cat([wr(d[ref][L]) for L in LAYERS], 1)
                        dot, nA2, nr2 = (dr * dA).sum(1), (dA * dA).sum(1), (dr * dr).sum(1)
                        stat[ref] = dict(beta=dot / nA2, cos=dot / (nA2 * nr2).sqrt(), ratio=(nr2 / nA2).sqrt())
                    # per layer cos (pooled over the batch) for the record
                    lay_cos = {f"cos_{ref}_L{L}": float((wr(d[ref][L]) * wr(d['A'][L])).sum()
                                                        / (wr(d[ref][L]).norm() * wr(d['A'][L]).norm()))
                               for ref in ("blank", "avg") for L in LAYERS}

                    def guided(dirs: dict) -> list:
                        lays = []
                        for L, (k, v, sw) in enumerate(B[1]):
                            if L in LAYERS:
                                v2 = v.float().clone()
                                v2[:, :, w0:w1] += (ALPHA - 1) * dirs[L][:, :, w0:w1]
                                v = v2.to(v.dtype)
                            lays.append((k, v, sw))
                        return lays

                    # blank with only its oracle-direction part (per frame beta · d_A)
                    bb = stat["blank"]["beta"][:, None, None, None]
                    d["blank_par"] = {L: bb * d["A"][L] for L in LAYERS}
                    aB = sample(B[0], B[1], noise)
                    aA_full = sample(A[0], A[1], noise)
                    acts = {g_: sample(B[0], guided(d[g_]), noise) for g_ in ("A", "blank", "avg", "blank_par")}
                    dBA = (aA_full - aB).reshape(nb, -1)
                    nBA2 = (dBA * dBA).sum(1)
                    nB = aB.reshape(nb, -1).norm(dim=1)
                for i in range(nb):
                    row = dict(item=f"{it['suite'].split('_')[1]}_{it['variant']}_t{it['task_id']}", **it,
                               episode_index=int(batch["episode_index"][i]), frame_index=int(batch["frame_index"][i]),
                               rel_BA=float(dBA[i].norm() / nB[i]), **lay_cos)
                    for ref in ("blank", "avg"):
                        for k_, v_ in stat[ref].items():
                            row[f"{k_}_{ref}"] = float(v_[i])
                    for g_, a_ in acts.items():
                        dg = (a_[i] - aB[i]).reshape(-1)
                        row[f"move_{g_}"] = float(dg @ dBA[i]) / max(float(nBA2[i]), 1e-12)
                        row[f"rel_{g_}"] = float(dg.norm() / nB[i])
                    rows.append(row)
            print(f"[{time.strftime('%H:%M:%S')}] item {ii + 1}/{len(its)} {it['instruction']}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "frames.csv", index=False)
    (out / "run.json").write_text(json.dumps(dict(args=vars(args), rows=len(df), wall_s=time.time() - t0), indent=1))
    summarize(out)


def summarize(out: Path) -> None:
    df = pd.read_csv(out / "frames.csv")
    cols = [c for c in df.columns if c.split("_")[0] in ("beta", "cos", "ratio", "move", "rel")]
    per = df.groupby("item")[cols].median().round(3)
    per.to_csv(out / "per_item.csv")
    print(per.to_string())
    print(df[cols].median().round(3).to_string())


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--summarize":
        summarize(Path(sys.argv[2]))
    else:
        main()
