"""Circuit tracing T084 (#19) open-loop: can a deployed policy tell which task a scene defaults to?

The oracle reference A of T072 / T084 is the scene's own training task — the one the policy falls back to when it
ignores the given instruction. Closed loop shows the oracle-free references (blank, mean, nearest-by-value) reach
about half of A's effect. Here, on dataset frames of A's task (decision window), every training instruction i of the
suite and the blank prompt are run with the same noise, and A is guessed as
  act  : argmin_i ‖a_i − a_blank‖   (the training task whose actions match the instruction-free actions)
  code : argmin_i ‖v_i − v_blank‖   at wrist tokens × VLM 12–14 values
  given: argmin_i ‖a_i − a_B‖       (the training task the policy actually does with the swapped sentence B)
per frame and by majority over a demo's frames. Accuracy = share where the guess is A.

Usage: python phase24_default.py --out <dir> --gpu 0 [--eps 10]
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
from phase24_align import LAYERS, WRIST, items  # noqa: E402
from phase24_guide import instr_set  # noqa: E402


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
        w0, w1 = WRIST
        for ii, it in enumerate(items()):
            prog = (0.02, 0.12, 0.25) if it["condition"] == "C4" else (0.45, 0.6, 0.75)
            eps = table.loc[table.task == it["original"], "episode_index"].to_numpy().copy()
            rng.shuffle(eps)
            picks = []
            for e in eps[: args.eps]:
                ix = cols.index[cols.episode_index == e].to_numpy()
                picks += [int(ix[round(p * (len(ix) - 1))]) for p in prog]
            train = [t["original"] for t in instr_set(it["suite"])]
            a_idx = train.index(it["original"])
            for bi, batch in enumerate(DataLoader(Subset(ds, picks), batch_size=args.batch, num_workers=8)):
                nb = len(batch["episode_index"])
                g = torch.Generator(device="cpu").manual_seed(args.seed * 100003 + ii * 1009 + bi)
                noise = torch.randn((nb, *noise_shape), generator=g).cuda()

                def ob_with(text: str, b: dict = batch, n: int = nb) -> dict:
                    b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
                    b2["task"] = [text] * n
                    return pre(b2)

                def run(text: str) -> tuple:
                    P = prefix(ob_with(text))
                    code = torch.cat([P[1][L][1][:, :, w0:w1].float().reshape(nb, -1) for L in LAYERS], 1)
                    return sample(P[0], P[1], noise).reshape(nb, -1), code

                with torch.inference_mode():
                    a_z, v_z = run("")
                    a_b, _ = run(it["instruction"])
                    acts, codes = zip(*(run(t) for t in train))
                    acts, codes = torch.stack(acts), torch.stack(codes)  # (10, nb, ·)
                    d_act = (acts - a_z[None]).norm(dim=2)
                    d_code = (codes - v_z[None]).norm(dim=2)
                    d_given = (acts - a_b[None]).norm(dim=2)
                for i in range(nb):
                    rows.append(dict(item=f"{it['suite'].split('_')[1]}_{it['variant']}_t{it['task_id']}",
                                     episode_index=int(batch["episode_index"][i]), a_idx=a_idx,
                                     guess_act=int(d_act[:, i].argmin()), guess_code=int(d_code[:, i].argmin()),
                                     guess_given=int(d_given[:, i].argmin()),
                                     rank_act=int((d_act[:, i] < d_act[a_idx, i]).sum()),
                                     rank_code=int((d_code[:, i] < d_code[a_idx, i]).sum()),
                                     rel_blank_A=float(d_act[a_idx, i] / acts[a_idx, i].norm())))
            print(f"[{time.strftime('%H:%M:%S')}] item {ii + 1}: {it['instruction']}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "frames.csv", index=False)
    (out / "run.json").write_text(json.dumps(dict(args=vars(args), rows=len(df), wall_s=time.time() - t0), indent=1))
    summarize(out)


def summarize(out: Path) -> None:
    df = pd.read_csv(out / "frames.csv")
    for k in ("act", "code", "given"):
        df[f"hit_{k}"] = df[f"guess_{k}"] == df.a_idx
    per = df.groupby("item")[["hit_act", "hit_code", "hit_given", "rank_act", "rank_code", "rel_blank_A"]].mean()
    # majority over a demo's frames
    maj = df.groupby(["item", "episode_index"]).agg(a=("a_idx", "first"), g=("guess_act", lambda x: x.mode()[0]))
    per["hit_act_demo"] = (maj.a == maj.g).groupby("item").mean()
    per = per.round(3)
    per.to_csv(out / "per_item.csv")
    print(per.to_string())
    print(df[["hit_act", "hit_code", "hit_given"]].mean().round(3).to_string())


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--summarize":
        summarize(Path(sys.argv[2]))
    else:
        main()
