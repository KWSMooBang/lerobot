"""Circuit tracing T073 (a): where does the action expert read "close the gripper now"? (next-step #8)

Open-loop, on dataset frames around the first grasp of each episode (first frame t_c whose demo gripper action is
"close" after the opening "open" stretch). B = t_c − --d-close (the executed part of the chunk, positions 0–9,
already closes), A = t_c − --d-open (still approaching; the executed part stays open). Both frames have the same
instruction, so A and B differ in the cameras and the State numbers only.

The VLM is run on A and B, and the action chunk is sampled from the same noise with the VLM keys/values the action
expert reads taken from A, from B, or from a mix (T071 hybrid caches, with per-frame position masks):
  inject  A's cache with B's entries in a region (does that region alone make A close?)
  remove  B's cache with A's entries in a region (does B still close without it?)
Regions: cameras (agentview cam1, wrist cam2), text (instruction words / State numbers and the rest), wrist layer
bands, and camera keys only / values only (T058: is the signal read through attention scores or through values?).
A run taking every entry from B must equal B exactly (checked).

Closing score c = mean normalised gripper action over chunk positions 0–9 (the executed part; + = close).
Per pair and region X: inject share = (c_X − c_A) / (c_B − c_A), remove share = (c_B − c_X) / (c_B − c_A).

Usage: python phase13_grasp.py --out <dir> --gpu 4 [--eps-per-suite 30] [--summarize-only]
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

from phase11_listen import TOK_STATE, TXT0, listen_tools  # noqa: E402

GRIP = 6
EXEC = 10  # executed chunk positions (n_action_steps)
# region name -> (layers or None = all, region key, part)
REG: dict[str, tuple[Any, str, str]] = {
    "all": (None, "all", "kv"),
    "img": (None, "img", "kv"),
    "cam1": (None, "cam1", "kv"),
    "cam2": (None, "cam2", "kv"),
    "txt": (None, "txt", "kv"),
    "instr": (None, "instr", "kv"),
    "state": (None, "state", "kv"),
    "cam2_L0-8": (list(range(9)), "cam2", "kv"),
    "cam2_L9-17": (list(range(9, 18)), "cam2", "kv"),
    "cam2_L12-14": ([12, 13, 14], "cam2", "kv"),
    "cam2_k": (None, "cam2", "k"),
    "cam2_v": (None, "cam2", "v"),
    "cam1_k": (None, "cam1", "k"),
    "cam1_v": (None, "cam1", "v"),
}


def grasp_events(ds: Any, eps: np.ndarray) -> pd.DataFrame:
    """first close of each episode: t_c = first frame with gripper action > 0 after the initial open stretch."""
    df = ds.hf_dataset.select_columns(["episode_index", "frame_index", "action"]).to_pandas()
    df["ds_index"] = np.arange(len(df))
    rows = []
    for e in eps:
        g = df[df.episode_index == e]
        a = np.stack(g.action.to_numpy())[:, GRIP]
        op = np.flatnonzero(a < 0)
        if not len(op):
            continue
        cl = np.flatnonzero((a > 0) & (np.arange(len(a)) > op[0]))
        if not len(cl):
            continue
        rows.append(dict(episode_index=int(e), t_close=int(g.frame_index.iloc[cl[0]]), length=len(g),
                         first_index=int(g.ds_index.iloc[0])))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=4)
    ap.add_argument("--eps-per-suite", type=int, default=30)
    ap.add_argument("--d-close", type=int, default=2)
    ap.add_argument("--d-open", type=int, default=15)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="pi05lib")
    ap.add_argument("--out-root", default=os.environ.get("SC_OUT_ROOT", "/outputs/VLA-shortcut-exps"))
    ap.add_argument("--limit", type=int, default=0, help="smoke: only this many pairs")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    if args.summarize_only:
        summarize(out)
        return
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    from collect import dataset_source, episode_table, gpu_lock, resolve_model
    from common import load_policy
    from torch.utils.data import DataLoader, Subset

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    t_start = time.time()
    rng = np.random.default_rng(args.seed)
    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)  # GPU 4: explicit instruction for this task
        table = episode_table(Path(args.out_root))
        m = resolve_model(args.model, Path(args.out_root))
        policy, pre, *_ = load_policy("pi05", m["ckpt"], "libero_spatial", 10, "cuda", m["adapter"])
        model = policy.model
        repo, root, rev = dataset_source(Path(args.out_root))
        ds = LeRobotDataset(repo, root=root, revision=rev)
        eps = []
        for s in sorted(table.suite.unique()):
            e = table.loc[table.suite == s, "episode_index"].to_numpy().copy()
            rng.shuffle(e)
            eps += list(e[: args.eps_per_suite * 2])  # spare: some episodes grasp too early
        ev = grasp_events(ds, np.array(eps)).merge(table[["episode_index", "task", "suite"]], on="episode_index")
        ev = ev[ev.t_close >= args.d_open + 1]
        ev = ev.groupby("suite", group_keys=False).apply(lambda g: g.head(args.eps_per_suite))
        if args.limit:
            ev = ev.head(args.limit)
        ev = ev.reset_index(drop=True)
        ev["idx_A"] = ev.first_index + ev.t_close - args.d_open
        ev["idx_B"] = ev.first_index + ev.t_close - args.d_close
        log(f"{len(ev)} grasp events: {ev.suite.value_counts().to_dict()}")

        prefix, sample, _ = listen_tools(policy)

        def masks_of(pad: Any, tokens: Any) -> dict[str, Any]:
            b, n = pad.shape
            pos = torch.arange(n, device=pad.device)[None].expand(b, n)
            i_state = torch.tensor([int(np.flatnonzero(t == TOK_STATE)[0]) for t in tokens.cpu().numpy()],
                                   device=pad.device)[:, None]
            txt = pos >= TXT0
            return dict(all=torch.ones_like(txt), img=pos < TXT0, cam1=pos < 256, cam2=(pos >= 256) & (pos < 512),
                        txt=txt, instr=txt & (pos > TXT0) & (pos < TXT0 + i_state),
                        state=txt & (pos >= TXT0 + i_state), text=txt)

        def mix(base: tuple, src: tuple, sel: Any, layers: Any, part: str) -> tuple[Any, list]:
            mm = sel[:, None, :, None]
            out_l = []
            for L, ((kb, vb, sw), (ks, vs, _)) in enumerate(zip(base[1], src[1], strict=True)):
                if layers is None or L in layers:
                    out_l.append((torch.where(mm, ks, kb) if "k" in part else kb,
                                  torch.where(mm, vs, vb) if "v" in part else vb, sw))
                else:
                    out_l.append((kb, vb, sw))
            # padding (and with it the action tokens' positions) follows whoever supplies the text entries
            pad = torch.where(sel & base[4]["text"], src[0], base[0]) if layers is None and part == "kv" else base[0]
            return pad, out_l

        rows, checks = [], []
        noise_shape = (model.config.chunk_size, model.config.max_action_dim)
        inter = [int(x) for ab in zip(ev.idx_A, ev.idx_B, strict=True) for x in ab]
        dl = DataLoader(Subset(ds, inter), batch_size=2 * args.batch, num_workers=8)
        fi = 0
        for bi, batch in enumerate(dl):
            nb = len(batch["episode_index"]) // 2
            g = torch.Generator(device="cpu").manual_seed(args.seed * 100003 + bi)
            noise = torch.randn((nb, *noise_shape), generator=g).cuda()
            noise2 = torch.randn((nb, *noise_shape), generator=g).cuda()
            with torch.inference_mode():
                ob = pre(batch)
                pad, lay, tokens, msk = prefix(ob)
                full = (pad, lay, tokens, msk)
                A_ = tuple(x[0::2] if torch.is_tensor(x) else None for x in full)
                B_ = tuple(x[1::2] if torch.is_tensor(x) else None for x in full)
                A = (A_[0], [(k[0::2], v[0::2], sw) for k, v, sw in lay], A_[2], A_[3])
                B = (B_[0], [(k[1::2], v[1::2], sw) for k, v, sw in lay], B_[2], B_[3])
                A = (*A, masks_of(A[0], A[2]))
                B = (*B, masks_of(B[0], B[2]))
                res = {"A": sample(A[0], A[1], noise), "B": sample(B[0], B[1], noise),
                       "A2": sample(A[0], A[1], noise2), "B2": sample(B[0], B[1], noise2)}
                if bi == 0:  # the re-implemented sampler equals the policy's own (same batch)
                    nf = torch.repeat_interleave(noise, 2, 0)
                    ref = policy.predict_action_chunk(ob, noise=nf)[:, :, :7].float()
                    checks.append(dict(check="sampler_vs_policy",
                                       max_abs=float((ref - sample(pad, lay, nf)).abs().max())))
                for name, (layers, rk, part) in REG.items():
                    # state / instr / txt masks come from the frame supplying the entries (same instruction)
                    p_i, l_i = mix(A, B, B[4][rk] | A[4][rk] if rk in ("state", "txt") else B[4][rk], layers, part)
                    res[f"inj:{name}"] = sample(p_i, l_i, noise)
                    p_r, l_r = mix(B, A, A[4][rk] | B[4][rk] if rk in ("state", "txt") else A[4][rk], layers, part)
                    res[f"rem:{name}"] = sample(p_r, l_r, noise)
                checks.append(dict(check="inject_all_eq_B", max_abs=float((res["inj:all"] - res["B"]).abs().max())))
                checks.append(dict(check="remove_all_eq_A", max_abs=float((res["rem:all"] - res["A"]).abs().max())))
            c = {k: v[:, :EXEC, GRIP].mean(1).cpu().numpy() for k, v in res.items()}
            mb = ev.iloc[fi : fi + nb]
            for i in range(nb):
                row = dict(mb.iloc[i])
                for k, v in c.items():
                    row[f"c_{k}"] = float(v[i])
                row["chunk_rel_AB"] = float((res["B"][i] - res["A"][i]).norm() / res["A"][i].norm())
                rows.append(row)
            fi += nb
            if bi % 5 == 0:
                log(f"batch {bi}: {fi} / {len(ev)} pairs")
    df = pd.DataFrame(rows)
    df.to_csv(out / "pairs.csv", index=False)
    chk = pd.DataFrame(checks).groupby("check").max_abs.max()
    print(chk.to_string())
    (out / "run.json").write_text(json.dumps(dict(args=vars(args), pairs=len(df), checks=chk.to_dict(),
                                                  wall_s=time.time() - t_start), indent=1))
    summarize(out)


def summarize(out: Path) -> None:
    """summary.csv: per suite (and all), for pairs whose closing score rises from A to B by more than the noise
    yardstick, inject / remove shares as ratios of sums (Σ(c_X − c_A) / Σ(c_B − c_A)), plus per-pair medians."""
    df = pd.read_csv(out / "pairs.csv")
    df["gap"] = df.c_B - df.c_A
    df["noise"] = 0.5 * ((df.c_A2 - df.c_A).abs() + (df.c_B2 - df.c_B).abs())
    ok = df[df.gap > 2 * df.noise.clip(lower=0.05)]
    rows = []
    for s, g in [*ok.groupby("suite"), ("all", ok)]:
        r: dict[str, Any] = dict(suite=s, n=len(g), n_total=int((df.suite == s).sum()) if s != "all" else len(df),
                                 c_A=g.c_A.mean(), c_B=g.c_B.mean(), gap=g.gap.mean(), noise=g.noise.mean())
        for name in REG:
            r[f"inj_{name}"] = float((g[f"c_inj:{name}"] - g.c_A).sum() / g.gap.sum())
            r[f"rem_{name}"] = float((g.c_B - g[f"c_rem:{name}"]).sum() / g.gap.sum())
            r[f"inj_{name}_med"] = float(((g[f"c_inj:{name}"] - g.c_A) / g.gap).median())
            r[f"rem_{name}_med"] = float(((g.c_B - g[f"c_rem:{name}"]) / g.gap).median())
        rows.append(r)
    sdf = pd.DataFrame(rows)
    sdf.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    cols = ["n", "n_total", "c_A", "c_B", "gap", "noise"] + [f"{d}_{n}" for n in REG for d in ("inj", "rem")]
    print(sdf.set_index("suite")[cols].round(3).T.to_string())


if __name__ == "__main__":
    main()
