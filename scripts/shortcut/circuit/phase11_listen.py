"""Circuit tracing T071: how much does each LIBERO suite listen to the instruction, and through which path
(next-step #6).

Open-loop, on dataset frames (`--eps-per-suite` episodes per suite × frames at `--progress` fractions). For each
frame the prefix (VLM) is run with the real instruction A and with a substitute B — "other" (another task of the
same suite, seeded per frame) and "blank" (empty instruction) — and the action chunk is sampled from the same noise
with the VLM keys/values the action expert reads taken from A, from B, or from a mix ("hybrid" caches): B only at
text positions (the action expert reads the words directly), B only at image positions (instruction mixed into
image tokens by VLM attention), B only at one camera, B only at wrist-camera layers 12–14 (the T056 path), B only
at image positions of VLM layers 0–8 / 9–17. A run with all positions from B must equal B exactly (checked).

Per frame: rel = ‖a_B − a_A‖ / ‖a_A‖ over the 50 × 7 normalised actions, the same for a second noise draw (yardstick),
and for each hybrid X the share of the A → B change it carries, proj = ⟨a_X − a_A, a_B − a_A⟩ / ‖a_B − a_A‖².
In run A, the action expert's attention probabilities are summed per prefix region (cam1, cam2, <bos>,
instruction words, State numbers, the rest of the text) and the action tokens themselves, per layer.

Usage: python phase11_listen.py --out <dir> --gpu 4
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

TXT0 = 768  # first text position in the prefix (3 cameras × 256 image tokens before it)
TOK_STATE, TOK_SEMI = 3040, 235289  # " State", ";" (PaliGemma tokenizer)
ATT_REG = ("cam1", "cam2", "bos", "instr", "state", "text_rest", "action")
# hybrid name -> (layers or None = all, position range taken from B)
HYB: dict[str, tuple[Any, tuple[int, int]]] = {
    "txt": (None, (TXT0, 10**6)),
    "img": (None, (0, TXT0)),
    "cam1": (None, (0, 256)),
    "cam2": (None, (256, 512)),
    "cam2_L12-14": ([12, 13, 14], (256, 512)),
    "img_L0-8": (list(range(9)), (0, TXT0)),
    "img_L9-17": (list(range(9, 18)), (0, TXT0)),
    "all": (None, (0, 10**6)),  # check: must equal B
}


def text_regions(tokens: Any, masks: Any) -> Any:
    """(b, n_text) int: 0 <bos>, 1 instruction (Task: … ,), 2 State numbers, 3 rest, -1 padding."""
    import torch

    t = tokens.cpu().numpy()
    m = masks.cpu().numpy().astype(bool)
    r = np.full(t.shape, -1)
    for i in range(len(t)):
        valid = np.flatnonzero(m[i])
        r[i, valid] = 3
        i_state = int(np.flatnonzero(t[i] == TOK_STATE)[0])
        i_end = i_state + int(np.flatnonzero(t[i, i_state:] == TOK_SEMI)[0])
        r[i, 1:i_state] = 1
        r[i, i_state + 2 : i_end] = 2
        r[i, 0] = 0
    return torch.from_numpy(r)


def listen_tools(policy: Any) -> tuple[Any, Any, Any]:
    """(prefix, sample, hybrid) for a loaded π0.5 policy (also used by phase12_fail.py).

    prefix(ob) -> (pad, [(k, v, sliding_window) per VLM layer], tokens, masks): the VLM cache the action expert reads.
    sample(pad, layers, noise) -> (b, 50, 7) normalised actions from that cache (equals predict_action_chunk).
    hybrid(A, B, spec) -> (pad, layers): A's cache with B's keys/values at spec = (layers or None, (p0, p1)).
    """
    import torch
    from transformers.cache_utils import DynamicCache

    from lerobot.policies.common.flow_matching import euler_integrate
    from lerobot.policies.common.vla_utils import make_att_2d_masks
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    model = policy.model
    lm = model.paligemma_with_expert.paligemma.model.language_model

    def prefix(ob: dict) -> tuple[Any, Any, Any, Any]:
        images, img_masks = policy._preprocess_images(ob)
        states, state_masks = policy._prepare_memory_states(ob)
        tokens, masks = ob[OBS_LANGUAGE_TOKENS], ob[OBS_LANGUAGE_ATTENTION_MASK]
        embs, pad, att = model.embed_prefix(images, img_masks, tokens, masks, states, state_masks)
        m4 = model._prepare_attention_masks_4d(
            make_att_2d_masks(pad, att), dtype=embs.dtype if model.use_typed_attention_masks else None)
        lm.config._attn_implementation = "eager"
        _, cache = model.paligemma_with_expert.forward(attention_mask=m4, position_ids=torch.cumsum(pad, 1) - 1,
                                                       past_key_values=None, inputs_embeds=[embs, None],
                                                       use_cache=True)
        return pad, [(k, v, sw) for k, v, sw in cache], tokens, masks

    def sample(pad: Any, layers: list, noise: Any) -> Any:
        cache = DynamicCache(tuple(layers))
        a = euler_integrate(lambda x, t: model.denoise_step(prefix_pad_masks=pad, past_key_values=cache, x_t=x,
                                                            timestep=t),
                            noise, model.config.num_inference_steps,
                            precompute_times=model.precompute_denoise_times)
        return a[:, :, :7].float()

    def hybrid(A: tuple, B: tuple, spec: tuple) -> tuple[Any, list]:
        lays, (p0, p1) = spec
        padA, cA = A[0], A[1]
        padB, cB = B[0], B[1]
        n = padA.shape[1]
        sel = torch.zeros(n, dtype=torch.bool, device=padA.device)
        sel[p0 : min(p1, n)] = True
        out_l = []
        for L, ((kA, vA, sw), (kB, vB, _)) in enumerate(zip(cA, cB)):
            if lays is None or L in lays:
                mm = sel[None, None, :, None]
                out_l.append((torch.where(mm, kB, kA), torch.where(mm, vB, vA), sw))
            else:
                out_l.append((kA, vA, sw))
        # the text padding mask (and with it the action tokens' positions) follows whoever supplies the text
        text_from_B = p1 > TXT0 and lays is None
        pad = torch.where(sel[None], padB, padA) if text_from_B else padA
        return pad, out_l

    return prefix, sample, hybrid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=4)
    ap.add_argument("--eps-per-suite", type=int, default=40)
    ap.add_argument("--progress", default="0.1,0.35,0.6,0.85")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="pi05lib")
    ap.add_argument("--out-root", default=os.environ.get("SC_OUT_ROOT", "/outputs/VLA-shortcut-exps"))
    ap.add_argument("--limit", type=int, default=0, help="smoke: only this many frames")
    ap.add_argument("--summarize-only", action="store_true", help="recompute the summaries from frames.csv")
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
    prog = [float(x) for x in args.progress.split(",")]
    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)  # GPU 4: explicit instruction for this task
        table = episode_table(Path(args.out_root))
        m = resolve_model(args.model, Path(args.out_root))
        policy, pre, *_ = load_policy("pi05", m["ckpt"], "libero_spatial", 10, "cuda", m["adapter"])
        model = policy.model
        repo, root, rev = dataset_source(Path(args.out_root))
        ds = LeRobotDataset(repo, root=root, revision=rev)
        cols = ds.hf_dataset.select_columns(["episode_index", "frame_index"]).to_pandas()
        tasks_of = {s: sorted(table.loc[table.suite == s, "task"].unique()) for s in table.suite.unique()}
        picks, other = [], []
        for s in sorted(tasks_of):
            eps = table.loc[table.suite == s, "episode_index"].to_numpy().copy()
            rng.shuffle(eps)
            for e in eps[: args.eps_per_suite]:
                ii = cols.index[cols.episode_index == e].to_numpy()
                task = table.loc[table.episode_index == e, "task"].item()
                for p in prog:
                    picks.append(int(ii[round(p * (len(ii) - 1))]))
                    other.append(str(rng.choice([t for t in tasks_of[s] if t != task])))
        if args.limit:
            picks, other = picks[: args.limit], other[: args.limit]
        meta = cols.loc[picks].reset_index().rename(columns={"index": "ds_index"})
        meta = meta.merge(table[["episode_index", "length", "task", "suite"]], on="episode_index", how="left")
        meta["progress"] = meta.frame_index / (meta.length - 1).clip(lower=1)
        meta["other_task"] = other

        lm = model.paligemma_with_expert.paligemma.model.language_model
        ex_layers = model.paligemma_with_expert.gemma_expert.model.layers
        n_ex = len(ex_layers)
        st: dict[str, Any] = {"att": None}
        att_acc: dict[str, np.ndarray] = {}

        def att_hook(L: int) -> Any:
            def hook(_m: Any, _inp: tuple, outp: Any) -> None:
                if st["att"] is None:
                    return
                w = outp[1]  # (b, h, q, kv) softmax probabilities (eager)
                oh, suite = st["att"]  # oh: (b, n_prefix, regions − 1) one-hot of the prefix regions
                ws = w.float().mean(dim=(1, 2))  # (b, kv): mean over heads and action queries
                n_pre = oh.shape[1]
                v = torch.cat([torch.einsum("bk,bkr->br", ws[:, :n_pre], oh), ws[:, n_pre:].sum(1, keepdim=True)], 1)
                v = v.cpu().numpy()
                for i in range(v.shape[0]):
                    a = att_acc.setdefault(suite[i], np.zeros((n_ex, len(ATT_REG) + 1)))
                    a[L, :-1] += v[i]
                    a[L, -1] += 1.0  # count of (frame, step)

            return hook

        hs = [ex_layers[L].self_attn.register_forward_hook(att_hook(L)) for L in range(n_ex)]

        prefix, sample, hybrid = listen_tools(policy)

        rows = []
        ok_all = []
        noise_shape = (model.config.chunk_size, model.config.max_action_dim)
        try:
            dl = DataLoader(Subset(ds, picks), batch_size=args.batch, num_workers=8)
            fi = 0
            for bi, batch in enumerate(dl):
                nb = len(batch["episode_index"])
                mb = meta.iloc[fi : fi + nb]
                g = torch.Generator(device="cpu").manual_seed(args.seed * 100003 + bi)
                noise = torch.randn((nb, *noise_shape), generator=g).cuda()
                noise2 = torch.randn((nb, *noise_shape), generator=g).cuda()

                def ob_with(task_list: list[str]) -> dict:
                    b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
                    b2["task"] = list(task_list)
                    return pre(b2)

                with torch.inference_mode():
                    obA = ob_with(list(batch["task"]))
                    A = prefix(obA)
                    reg_txt = text_regions(A[2], A[3]).to(A[0].device)
                    reg = torch.full(A[0].shape, -1, dtype=torch.long, device=A[0].device)
                    reg[:, 0:256], reg[:, 256:512] = 0, 1
                    reg[:, TXT0:] = torch.where(reg_txt >= 0, reg_txt + 2, -1)
                    reg[~A[0].bool()] = -1
                    oh = torch.nn.functional.one_hot(reg.clamp(min=0), len(ATT_REG) - 1).float()
                    oh[reg < 0] = 0
                    st["att"] = (oh, mb.suite.tolist())
                    aA = sample(A[0], A[1], noise)
                    st["att"] = None
                    if bi == 0:  # the re-implemented sampler equals the policy's own
                        ref = policy.predict_action_chunk(obA, noise=noise)[:, :, :7].float()
                        ok_all.append(dict(check="sampler_vs_policy", max_abs=float((ref - aA).abs().max())))
                    aA2 = sample(A[0], A[1], noise2)
                    res: dict[str, Any] = {"A": aA, "A_noise2": aA2}
                    for bname, tl in (("other", mb.other_task.tolist()), ("blank", [""] * nb)):
                        B = prefix(ob_with(tl))
                        res[f"{bname}:B"] = sample(B[0], B[1], noise)
                        for hname, spec in HYB.items():
                            pad, lay = hybrid(A, B, spec)
                            res[f"{bname}:{hname}"] = sample(pad, lay, noise)
                        ok_all.append(dict(check=f"all_eq_B_{bname}",
                                           max_abs=float((res[f"{bname}:all"] - res[f"{bname}:B"]).abs().max())))
                ref = aA.reshape(nb, -1)
                nA = ref.norm(dim=1)
                for i in range(nb):
                    row = dict(mb.iloc[i])
                    row["rel_noise2"] = float((aA2[i] - aA[i]).norm() / nA[i])
                    for bname in ("other", "blank"):
                        d = (res[f"{bname}:B"][i] - aA[i]).reshape(-1)
                        dd = float(d @ d)
                        row[f"{bname}_rel"] = float(d.norm() / nA[i])
                        row[f"{bname}_grip_flip"] = float(((res[f"{bname}:B"][i, :, 6] > 0) != (aA[i, :, 6] > 0))
                                                          .float().mean())
                        for hname in HYB:
                            dx = (res[f"{bname}:{hname}"][i] - aA[i]).reshape(-1)
                            row[f"{bname}_{hname}_proj"] = float(dx @ d) / max(dd, 1e-12)
                            row[f"{bname}_{hname}_rel"] = float(dx.norm() / nA[i])
                    rows.append(row)
                fi += nb
                if bi % 10 == 0:
                    log(f"batch {bi}: {fi} / {len(picks)} frames")
        finally:
            for h in hs:
                h.remove()
    df = pd.DataFrame(rows)
    df.to_csv(out / "frames.csv", index=False)
    chk = pd.DataFrame(ok_all).groupby("check").max_abs.max()
    print(chk.to_string())
    arows = []
    for s, a in att_acc.items():
        for L in range(n_ex):
            r = dict(suite=s, layer=L)
            for j, rn in enumerate(ATT_REG):
                r[rn] = a[L, j] / a[L, -1]
            arows.append(r)
    pd.DataFrame(arows).to_csv(out / "attention.csv", index=False)
    summarize(out)
    (out / "run.json").write_text(json.dumps(dict(args=vars(args), frames=len(df), checks=chk.to_dict(),
                                                  wall_s=time.time() - t_start), indent=1))


def summarize(out: Path) -> None:
    """summary.csv (per suite), by_progress.csv (per suite × progress fifth), attention summary — from frames.csv and
    attention.csv. share = Σ_frames proj·rel² / Σ rel² (share of the total squared change); abs = mean proj·rel (the
    path's change along A → B in units of ‖a_A‖)."""
    df = pd.read_csv(out / "frames.csv")
    adf = pd.read_csv(out / "attention.csv")
    df["pbin"] = (df.progress * 5).clip(0, 4.99).astype(int)

    def summ(g: pd.DataFrame) -> dict[str, Any]:
        r: dict[str, Any] = dict(n=len(g), rel_noise2_mean=g.rel_noise2.mean(), rel_noise2_median=g.rel_noise2.median())
        for bname in ("other", "blank"):
            rel = g[f"{bname}_rel"]
            r[f"{bname}_rel_mean"], r[f"{bname}_rel_median"] = rel.mean(), rel.median()
            r[f"{bname}_rel_over_noise"] = (rel / g.rel_noise2).median()
            r[f"{bname}_grip_flip"] = g[f"{bname}_grip_flip"].mean()
            for hname in HYB:
                pr = g[f"{bname}_{hname}_proj"]
                r[f"{bname}_{hname}_share"] = float((pr * rel**2).sum() / (rel**2).sum())
                r[f"{bname}_{hname}_abs"] = float((pr * rel).mean())
        return r

    sdf = pd.DataFrame([dict(suite=s, **summ(g)) for s, g in df.groupby("suite")])
    sdf.to_csv(out / "summary.csv", index=False)
    pdf = pd.DataFrame([dict(suite=s, pbin=b, **summ(g)) for (s, b), g in df.groupby(["suite", "pbin"])])
    pdf.to_csv(out / "by_progress.csv", index=False)
    words = df.groupby("suite").task.apply(lambda t: t.str.split().str.len().mean())
    asum = adf.groupby("suite")[list(ATT_REG)].mean()
    asum["instr_words"] = words
    asum["instr_per_word"] = asum.instr / (words + 2)  # + "Task", ":"
    asum.to_csv(out / "attention_summary.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 80)
    print(sdf.set_index("suite").round(3).T.to_string())
    print(asum.round(4).to_string())


if __name__ == "__main__":
    main()
