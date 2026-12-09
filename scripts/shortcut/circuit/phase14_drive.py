"""Circuit tracing T074 (4b): do the heads that move the decision heads' queries move the deployed decision?

phase14_qk.py split the score change S → B of the grasp-decision heads (L15h4, L15h2, ...) into query × key
components: most of it is the query moving, and the query moves because earlier action-expert heads (the "drivers",
e.g. L14h1 reading the wrist camera) write a different output. Here, with the deployed sampler (all 10 denoising steps,
bf16, the same 160 pairs and noise as phase14_heads.py), the drivers' head outputs (attention output of those heads,
before o_proj) are swapped between S (B's cache with A's image keys / values) and B:
  rem: B's cache, drivers output what they output in S;   inj: S's cache, drivers output what they output in B
  …_fixP: the same, with the decision heads' attention patterns held at the run's own condition (B for rem, S for
          inj), so the drivers can act only through other paths (values, MLPs, later heads that are not held);
  …_rand: as many random heads from the drivers' layers (not drivers, not decision heads), two draws.
  L14h1 alone (rem / inj).
Measures: c (final normalised gripper, chunk 0–9, + = close), flips, the first closing position in the chunk.

Usage: python phase14_drive.py --out <dir> --gpu 0 --drivers 14.1,13.3,14.4,12.3 [--limit N]
       python phase14_drive.py --summarize <dir>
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

from phase11_listen import TXT0, listen_tools  # noqa: E402

P13 = Path("/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase13")
GRIP, EXEC = 6, 10


def heads_of(s: str) -> list[tuple[int, int]]:
    return [tuple(int(v) for v in x.split(".")) for x in s.split(",") if x]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="this many pairs per suite")
    ap.add_argument("--drivers", required=True, help="L.h list of driver heads")
    ap.add_argument("--decision", default="15.4,15.2,14.1,16.6,14.4,16.0,16.7")
    ap.add_argument("--model", default="pi05lib")
    ap.add_argument("--out-root", default=os.environ.get("SC_OUT_ROOT", "/outputs/VLA-shortcut-exps"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    import transformers.models.gemma.modeling_gemma as mg
    from collect import dataset_source, gpu_lock, resolve_model
    from common import load_policy
    from torch.utils.data import DataLoader, Subset

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    drivers = heads_of(args.drivers)
    decision = [hd for hd in heads_of(args.decision) if hd not in drivers]
    rng = np.random.default_rng(0)
    dl_layers = sorted({L for L, _ in drivers})
    pool = [(L, h) for L in dl_layers for h in range(8) if (L, h) not in drivers and (L, h) not in decision]
    rand = [[pool[i] for i in rng.choice(len(pool), len(drivers), replace=False)] for _ in range(2)]

    def by_layer(hs: list) -> dict:
        d: dict[int, list[int]] = {}
        for L, h in hs:
            d.setdefault(L, []).append(h)
        return d

    conds = {"drv": by_layer(drivers), "L14h1": {14: [1]}, "rand0": by_layer(rand[0]), "rand1": by_layer(rand[1])}
    decP = by_layer(decision)

    # eager attention: record outputs (driver / random layers) and patterns (decision layers); replay either
    orig_eager = mg.eager_attention_forward
    st = {"mode": None, "i": 0, "nL": 18, "recO": {}, "recP": {}, "selO": {}, "selP": {}, "srcO": None, "srcP": None,
          "keepO": set(), "keepP": set()}

    def eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):  # noqa: ANN001, ANN202
        if st["mode"] is None:
            return orig_eager(module, query, key, value, attention_mask, scaling, dropout, **kw)
        ks, vs = mg.repeat_kv(key, module.num_key_value_groups), mg.repeat_kv(value, module.num_key_value_groups)
        w = torch.matmul(query, ks.transpose(2, 3)) * scaling
        if attention_mask is not None:
            w = w + attention_mask
        w = torch.nn.functional.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
        i, L = st["i"], st["i"] % st["nL"]
        if st["mode"] == "replay" and L in st["selP"]:
            w = w.clone()
            hs = st["selP"][L]
            w[:, hs] = st["srcP"][i][:, hs]
        o = torch.matmul(w, vs)
        if st["mode"] == "record":
            if L in st["keepO"]:
                st["recO"][i] = o
            if L in st["keepP"]:
                st["recP"][i] = w
        elif L in st["selO"]:
            o = o.clone()
            hs = st["selO"][L]
            o[:, hs] = st["srcO"][i][:, hs]
        st["i"] += 1
        return o.transpose(1, 2).contiguous(), w

    mg.eager_attention_forward = eager

    t0 = time.time()
    pairs = pd.read_csv(P13 / "run_a" / "pairs.csv")
    if args.limit:
        pairs = pd.concat([g.head(args.limit) for _, g in pairs.groupby("suite")])
    pairs = pairs.reset_index(drop=True)
    st["keepO"] = {L for c in conds.values() for L in c}
    st["keepP"] = set(decP)
    rows = []
    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)  # GPU 0: explicit instruction for this task
        m = resolve_model(args.model, Path(args.out_root))
        policy, pre, *_ = load_policy("pi05", m["ckpt"], "libero_spatial", 10, "cuda", m["adapter"])
        model = policy.model
        model.requires_grad_(False)
        st["nL"] = len(model.paligemma_with_expert.gemma_expert.model.layers)
        repo, root, rev = dataset_source(Path(args.out_root))
        ds = LeRobotDataset(repo, root=root, revision=rev)
        prefix, sample, _ = listen_tools(policy)
        shape = (model.config.chunk_size, model.config.max_action_dim)
        inter = [int(x) for ab in zip(pairs.idx_A, pairs.idx_B, strict=True) for x in ab]
        dl = DataLoader(Subset(ds, inter), batch_size=2 * args.batch, num_workers=8)
        fi = 0
        for bi, batch in enumerate(dl):
            nb = len(batch["episode_index"]) // 2
            g = torch.Generator(device="cpu").manual_seed(bi)
            noise = torch.randn((nb, *shape), generator=g).cuda()
            with torch.no_grad():
                pad, lay, _tok, _msk = prefix(pre(batch))
            padB = pad[1::2]
            img = torch.zeros(pad.shape[1], dtype=torch.bool, device=pad.device)
            img[:TXT0] = True
            mm = img[None, None, :, None]
            S = [(torch.where(mm, k[0::2], k[1::2]), torch.where(mm, v[0::2], v[1::2]), sw) for k, v, sw in lay]
            B = [(k[1::2], v[1::2], sw) for k, v, sw in lay]
            res = {}

            def run(cache: list) -> np.ndarray:
                st["i"] = 0
                a = sample(padB, cache, noise)[:, :EXEC, GRIP].float()
                return a.cpu().numpy()

            with torch.no_grad():
                rec = {}
                for name, cache in (("S", S), ("B", B)):
                    st.update(mode="record", recO={}, recP={})
                    res[name] = run(cache)
                    rec[name] = (st["recO"], st["recP"])
                for cn, sel in conds.items():
                    for kind, cache, own, other in (("rem", B, "B", "S"), ("inj", S, "S", "B")):
                        for fix in (False, True):
                            if fix and cn not in ("drv", "L14h1"):
                                continue
                            st.update(mode="replay", selO=sel, srcO=rec[other][0],
                                      selP=decP if fix else {}, srcP=rec[own][1])
                            res[f"{cn}_{kind}{'_fixP' if fix else ''}"] = run(cache)
                # the decision heads' patterns from the other condition (for reference: how much they carry alone)
                for kind, cache, other in (("rem", B, "S"), ("inj", S, "B")):
                    st.update(mode="replay", selO={}, srcO=None, selP=decP, srcP=rec[other][1])
                    res[f"decP_{kind}"] = run(cache)
                st.update(mode=None, recO={}, recP={}, srcO=None, srcP=None)
            mb = pairs.iloc[fi : fi + nb]
            for i in range(nb):
                r = dict(pair=fi + i, episode_index=int(mb.episode_index.iloc[i]), suite=mb.suite.iloc[i])
                for k, a in res.items():
                    r[f"c_{k}"] = float(a[i].mean())
                    cl = np.nonzero(a[i] > 0)[0]
                    r[f"first_{k}"] = int(cl[0]) if len(cl) else EXEC
                rows.append(r)
            fi += nb
            df = pd.DataFrame(rows)
            log(f"batch {bi}: {fi}/{len(pairs)}; c_S {df.c_S.mean():.3f} c_B {df.c_B.mean():.3f}; drv rem "
                f"{df.c_drv_rem.mean():.3f} inj {df.c_drv_inj.mean():.3f}")
    pd.DataFrame(rows).to_csv(out / "pairs.csv", index=False)
    (out / "run.json").write_text(json.dumps(dict(args=vars(args), drivers=drivers, decision=decision,
                                                  rand=[list(map(list, r)) for r in rand], pairs=len(rows),
                                                  wall_s=time.time() - t0), indent=1))
    summarize(out)


def summarize(out: Path) -> None:
    df = pd.read_csv(out / "pairs.csv")
    info = json.loads((out / "run.json").read_text())
    gap = (df.c_B - df.c_S).sum()
    names = []
    for c in df.columns:
        if c.startswith("c_") and "_rem" in c:
            n = c[2:].replace("_fixP", "").rsplit("_rem", 1)[0]
            if n not in names:
                names.append(n)
    tab = []
    for n in names:
        for fix in ("", "_fixP"):
            if f"c_{n}_rem{fix}" not in df:
                continue
            tab.append(dict(
                cond=n + fix,
                rem=(df.c_B - df[f"c_{n}_rem{fix}"]).sum() / gap, inj=(df[f"c_{n}_inj{fix}"] - df.c_S).sum() / gap,
                flip_rem=float((df[f"c_{n}_rem{fix}"] < 0).mean()), flip_inj=float((df[f"c_{n}_inj{fix}"] > 0).mean()),
                first_rem=float(df[f"first_{n}_rem{fix}"].median()), first_inj=float(df[f"first_{n}_inj{fix}"].median())))
    t = pd.DataFrame(tab).set_index("cond")
    t.to_csv(out / "drive.csv")
    pd.set_option("display.width", 200)
    txt = (f"pairs {len(df)}; drivers {info['drivers']}; decision heads held in _fixP {info['decision']}; random "
           f"{info['rand']}\nfirst closing position (median): S {df.first_S.median()}, B {df.first_B.median()}\n"
           "== share of the S → B change of c (rem: B + S's outputs, inj: S + B's outputs), flips, first closing "
           "position (10 = none)\n" + t.round(3).to_string())
    print(txt)
    (out / "summary.txt").write_text(txt + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--summarize":
        summarize(Path(sys.argv[2]))
    else:
        main()
