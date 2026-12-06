"""Circuit tracing phase 4 (T054): what do the attribution graphs' important features respond to?

1. Select features from phase-3 graphs (graph_a.py run): (stream, layer, feature) ranked by Σ|TE| over all graphs.
2. Sweep: run the deployed policy (as loaded, bf16) on many dataset frames (four suites) with hooks on the
   selected layers' MLP inputs; encode with the transcoders (TopK) and keep each selected feature's activation
   at every prefix token (VLM) or every action token × denoising step (action expert), plus the images the model
   saw (224 px), token ids, state, predicted action chunk.
3. Per feature: density, region profile, mean spatial map, top frames (one per episode) with patch heat maps,
   top text tokens, correlations with episode progress / gripper state / predicted action, step & chunk profiles.

    PYTHONPATH=src <venv>/bin/python scripts/shortcut/circuit/feat_interp.py --out <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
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

from phase2b import TC_ROOT, spearman  # noqa: E402

GRAPHS = "/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase3/run1"
P2B = "/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase2b/run1"
REGIONS = ("cam1", "cam2", "text")
ACT_DIMS = ("x", "y", "z", "rx", "ry", "rz", "grip")


def select_features(graph_dir: Path, n_vlm: int, n_ae: int, n_ae_mid: int) -> pd.DataFrame:
    rows = []
    for p in sorted((graph_dir / "graphs").glob("*.json")):
        g = json.loads(p.read_text())
        i = g["info"]
        for nd in g["nodes"]:
            if nd["kind"] == "feat":
                rows.append(dict(stream=nd["stream"], layer=nd["layer"], feature=nd["feature"], group=nd["group"],
                                 te=nd["te"], obs=i["obs"], k=i["k"], target=i["target"], suite=i["suite"]))
    df = pd.DataFrame(rows)
    df["ate"] = df.te.abs()
    keys = ["stream", "layer", "feature"]
    agg = df.groupby(keys).agg(sum_ate=("ate", "sum"), max_ate=("ate", "max")).reset_index()
    ng = df.drop_duplicates([*keys, "obs", "k", "target"]).groupby(keys).size().rename("n_graphs")
    agg = agg.merge(ng.reset_index(), on=keys)
    reg = df.groupby(["stream", "layer", "feature", "group"]).ate.sum().unstack(fill_value=0)
    agg = agg.merge(reg.reset_index(), on=["stream", "layer", "feature"], how="left")
    agg["main_region"] = agg[[c for c in reg.columns]].idxmax(axis=1)
    sgn = df.groupby(["stream", "layer", "feature", "target"]).te.sum().unstack()
    agg = agg.merge(sgn.add_prefix("te_").reset_index(), on=["stream", "layer", "feature"], how="left")
    suites = df.groupby(["stream", "layer", "feature"]).suite.agg(lambda s: ",".join(sorted(set(s))))
    agg = agg.merge(suites.rename("graph_suites").reset_index(), on=["stream", "layer", "feature"])
    top_ae = agg[agg.stream == "suf"].nlargest(n_ae, "sum_ate")
    mid = agg[(agg.stream == "suf") & agg.layer.between(1, 16) & ~agg.index.isin(top_ae.index)].nlargest(n_ae_mid, "sum_ate")
    sel = pd.concat([agg[agg.stream == "pre"].nlargest(n_vlm, "sum_ate"), top_ae, mid])
    return sel.reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--graphs", default=GRAPHS)
    ap.add_argument("--n-vlm", type=int, default=40)
    ap.add_argument("--n-ae", type=int, default=30)
    ap.add_argument("--n-ae-mid", type=int, default=15, help="extra action-expert features from layers 1–16")
    ap.add_argument("--eps-per-suite", type=int, default=100)
    ap.add_argument("--frames-per-ep", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--top", type=int, default=8, help="top frames per feature in montages")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--tc-gpu", type=int, default=2)
    ap.add_argument("--model", default="pi05lib")
    ap.add_argument("--tc-root", default=TC_ROOT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--analyze-only", action="store_true", help="reuse sweep.npz in --out")
    ap.add_argument("--out-root", default=os.environ.get("SC_OUT_ROOT", "/outputs/VLA-shortcut-exps"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    t0 = time.time()
    sel = select_features(Path(args.graphs), args.n_vlm, args.n_ae, args.n_ae_mid)
    sel.to_csv(out / "selected.csv", index=False)
    log(f"selected {len(sel)} features: VLM layers {sorted(sel[sel.stream == 'pre'].layer.unique().tolist())}, "
        f"AE layers {sorted(sel[sel.stream == 'suf'].layer.unique().tolist())}")
    if not args.analyze_only:
        sweep(args, sel, out, log)
    analyze(args, sel, out, log)
    (out / "run.json").write_text(json.dumps(dict(args=vars(args), wall_s=time.time() - t0), indent=1))


def sweep(args: Any, sel: pd.DataFrame, out: Path, log: Any) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = f"{args.gpu},{args.tc_gpu}"
    import torch
    from collect import dataset_source, episode_table, gpu_lock, resolve_model
    from torch.utils.data import DataLoader, Subset
    from transcoder import Transcoder

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu, args.tc_gpu], allow_any=True)  # GPUs 1, 2: explicit instruction for this task
        from common import load_policy

        table = episode_table(Path(args.out_root))
        rng = np.random.default_rng(args.seed)
        eps = []
        for _s, grp in table.groupby("suite"):
            eps += rng.choice(grp.episode_index.to_numpy(), min(args.eps_per_suite, len(grp)), replace=False).tolist()
        obs_tab = pd.read_csv(Path(P2B) / "interventions.csv", usecols=["obs", "ep", "frame"]).drop_duplicates("obs")
        m = resolve_model(args.model, Path(args.out_root))
        policy, pre, _post, _ep, _epo, tokenizer, _ = load_policy("pi05", m["ckpt"], "libero_spatial", 10, "cuda",
                                                                 m["adapter"])
        model = policy.model
        repo, root, rev = dataset_source(Path(args.out_root))
        ds = LeRobotDataset(repo, root=root, revision=rev)
        cols = ds.hf_dataset.select_columns(["episode_index", "frame_index"]).to_pandas()
        picks = []
        for e in sorted(set(eps)):
            ii = cols.index[cols.episode_index == e].to_numpy()
            picks += ii[np.linspace(0, len(ii) - 1, min(args.frames_per_ep, len(ii))).round().astype(int)].tolist()
        for r in obs_tab.itertuples():  # the phase-3 graph observations themselves
            picks.append(int(cols.index[(cols.episode_index == r.ep) & (cols.frame_index == r.frame)][0]))
        picks = list(dict.fromkeys(picks))
        log(f"sweep: {len(picks)} frames from {len(set(eps))} episodes")

        tcs: dict[tuple[str, int], Any] = {}
        feats: dict[tuple[str, int], Any] = {}
        col_of: dict[tuple[str, int], list[int]] = {}
        sv = sel[sel.stream == "pre"].reset_index(drop=True)
        sa = sel[sel.stream == "suf"].reset_index(drop=True)
        for s_, tab in (("pre", sv), ("suf", sa)):
            for L, grp in tab.groupby("layer"):
                name = f"{'pg' if s_ == 'pre' else 'ae'}{int(L):02d}"
                tcs[(s_, int(L))] = Transcoder.load(Path(args.tc_root) / name, "cuda:1").eval()
                feats[(s_, int(L))] = torch.tensor(grp.feature.to_numpy(), device="cuda:1")
                col_of[(s_, int(L))] = grp.index.tolist()
        pwe = model.paligemma_with_expert
        mods = {"pre": pwe.paligemma.model.language_model.layers, "suf": pwe.gemma_expert.model.layers}
        n_steps = model.config.num_inference_steps
        st: dict[str, Any] = {}
        cur: dict[str, Any] = {}

        def acts_of(key: tuple, x: Any, t: Any) -> Any:
            tc = tcs[key]
            with torch.no_grad():
                vals, idx, _ = tc.encode(x.reshape(-1, x.shape[-1]).to("cuda:1").float(), t)
                hit = idx[:, :, None] == feats[key][None, None]  # (N, k, nF)
                return (vals[:, :, None] * hit).sum(1).reshape(*x.shape[:-1], -1)

        def hook_for(key: tuple) -> Any:
            def pg_hook(_m: Any, inp: tuple, _out: Any) -> None:
                a = acts_of(key, inp[0], None)  # (B, Lp, nF)
                cur["vlm"][:, col_of[key]] = a.permute(0, 2, 1).half().cpu().numpy()

            def ae_hook(_m: Any, inp: tuple, _out: Any) -> None:
                x = inp[0]
                k = st["k"][key]
                st["k"][key] += 1
                tv = torch.full((x.shape[0] * x.shape[1],), 1.0 - k / n_steps, device="cuda:1")
                a = acts_of(key, x, tv)  # (B, 50, nF)
                cur["ae"][:, col_of[key], k] = a.permute(0, 2, 1).half().cpu().numpy()

            return pg_hook if key[0] == "pre" else ae_hook

        orig_embed, orig_img = model.embed_prefix, policy._preprocess_images

        def embed_wrapped(*a: Any, **kw: Any) -> Any:
            o = orig_embed(*a, **kw)
            st["pad"] = o[1]
            st["k"] = {key: 0 for key in tcs if key[0] == "suf"}
            cur["vlm"] = np.zeros((o[0].shape[0], len(sv), o[0].shape[1]), np.float16)
            return o

        def img_wrapped(batch: Any) -> Any:
            imgs, masks = orig_img(batch)
            st["imgs"] = [((im.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
                          for im in imgs[:2]]
            return imgs, masks

        model.embed_prefix = embed_wrapped
        policy._preprocess_images = img_wrapped
        hs = [mods[key[0]][key[1]].mlp.register_forward_hook(hook_for(key)) for key in tcs]

        def v_hook(_m: Any, _inp: tuple, o: Any) -> None:
            cur["v"][:, st["kv"]] = o[:, :, : len(ACT_DIMS)].float().cpu().numpy()
            st["kv"] += 1

        hs.append(model.action_out_proj.register_forward_hook(v_hook))
        V, A, IMG1, IMG2, PAD, TOK, TOKM, ACT, STATE, VEL = [], [], [], [], [], [], [], [], [], []
        torch.manual_seed(args.seed)
        try:
            for bi, batch in enumerate(DataLoader(Subset(ds, picks), batch_size=args.batch, num_workers=8)):
                b = len(batch["episode_index"])
                cur["ae"] = np.zeros((b, len(sa), n_steps, policy.config.chunk_size), np.float16)
                cur["v"] = np.zeros((b, n_steps, policy.config.chunk_size, len(ACT_DIMS)), np.float32)
                st["kv"] = 0
                ob = pre(batch)
                with torch.inference_mode():
                    act = policy.predict_action_chunk(ob)
                V.append(cur["vlm"])
                A.append(cur["ae"])
                IMG1.append(st["imgs"][0])
                IMG2.append(st["imgs"][1])
                PAD.append(st["pad"].cpu().numpy())
                TOK.append(ob["observation.language.tokens"].cpu().numpy())
                TOKM.append(ob["observation.language.attention_mask"].cpu().numpy())
                ACT.append(act.float().cpu().numpy()[:, :, : len(ACT_DIMS)])
                VEL.append(cur["v"])
                STATE.append(batch["observation.state"].float().numpy())
                if bi % 25 == 0:
                    log(f"batch {bi}: {sum(len(v) for v in V)} / {len(picks)} frames")
        finally:
            for h in hs:
                h.remove()
            model.embed_prefix, policy._preprocess_images = orig_embed, orig_img
        meta = cols.loc[picks].reset_index().rename(columns={"index": "ds_index"})
        meta = meta.merge(table[["episode_index", "length", "task", "suite"]], on="episode_index", how="left")
        meta["progress"] = meta.frame_index / (meta.length - 1).clip(lower=1)
        meta.to_csv(out / "frames.csv", index=False)
        np.savez(out / "sweep.npz", vlm=np.concatenate(V), ae=np.concatenate(A), img1=np.concatenate(IMG1),
                 img2=np.concatenate(IMG2), pad=np.concatenate(PAD), tok=np.concatenate(TOK),
                 tokm=np.concatenate(TOKM), act=np.concatenate(ACT), state=np.concatenate(STATE), vel=np.concatenate(VEL),
                 image_keys=np.array(list(policy.config.image_features)[:2]))
        vocab = {int(t): tokenizer.decode([int(t)]) for t in np.unique(np.concatenate(TOK))}
        (out / "vocab.json").write_text(json.dumps(vocab))
        log(f"sweep saved ({len(picks)} frames)")


def analyze(args: Any, sel: pd.DataFrame, out: Path, log: Any) -> None:
    from PIL import Image, ImageDraw

    z = np.load(out / "sweep.npz")
    meta = pd.read_csv(out / "frames.csv")
    vocab = {int(k): v for k, v in json.loads((out / "vocab.json").read_text()).items()}
    vlm, ae, pad, tok, tokm, act, state, vel = (z[k] for k in ("vlm", "ae", "pad", "tok", "tokm", "act", "state", "vel"))
    imgs = (z["img1"], z["img2"])
    n_fr, _, lp = vlm.shape
    lt = tok.shape[1]
    text_off = lp - lt
    region = np.array(["cam1"] * 256 + ["cam2"] * 256 + ["cam3"] * 256 + ["text"] * (lp - 768))
    grip_w = state[:, 6] - state[:, 7]  # LIBERO gripper qpos (two fingers): width
    sv = sel[sel.stream == "pre"].reset_index(drop=True)
    sa = sel[sel.stream == "suf"].reset_index(drop=True)
    (out / "montages").mkdir(exist_ok=True)
    cards = []

    def heat_tile(img: np.ndarray, amap: np.ndarray, vmax: float, size: int = 168) -> Image.Image:
        """image (224) with a 16×16 activation map overlaid (red alpha) and the max patch boxed."""
        base = Image.fromarray(img).convert("RGB")
        lo = amap.min()
        a = np.clip((amap.reshape(16, 16) - lo) / max(amap.max() - lo, 1e-6), 0, 1) ** 1.5  # per image
        ov = np.zeros((16, 16, 4), np.uint8)
        ov[..., 0] = 255
        ov[..., 3] = (a * 170).astype(np.uint8)
        ovi = Image.fromarray(ov, "RGBA").resize((224, 224), Image.NEAREST)
        base = Image.alpha_composite(base.convert("RGBA"), ovi)
        r, c = divmod(int(amap.argmax()), 16)
        ImageDraw.Draw(base).rectangle([c * 14, r * 14, c * 14 + 13, r * 14 + 13], outline=(255, 255, 0, 255), width=2)
        return base.convert("RGB").resize((size, size), Image.BILINEAR)

    def top_frames(score: np.ndarray, n: int) -> list[int]:
        order = np.argsort(-score)
        seen, outl = set(), []
        for i in order:
            if score[i] <= 0:
                break
            e = int(meta.episode_index[i])
            if e in seen:
                continue
            seen.add(e)
            outl.append(int(i))
            if len(outl) == n:
                break
        return outl

    for j, r in sv.iterrows():
        a = vlm[:, j].astype(np.float32) * pad  # (n_fr, lp)
        reg_max = {g: a[:, region == g].max(1) for g in REGIONS}
        reg_mean_active = {g: float((a[:, region == g] > 0).mean()) for g in REGIONS}
        main = r.main_region if r.main_region in REGIONS else "cam2"
        score = reg_max[main]
        tops = top_frames(score, args.top)
        card = dict(stream="pre", layer=int(r.layer), feature=int(r.feature), name=f"VLM{int(r.layer)} f{int(r.feature)}",
                    main_region=main, sum_ate=float(r.sum_ate), n_graphs=int(r.n_graphs),
                    graph_te={c[3:]: (None if pd.isna(r[c]) else float(r[c])) for c in sel.columns if c.startswith("te_")},
                    density={g: reg_mean_active[g] for g in REGIONS},
                    frames_active={g: float((reg_max[g] > 0).mean()) for g in REGIONS},
                    score_cv=float(score.std() / max(score.mean(), 1e-9)),
                    corr_progress=spearman(score, meta.progress.to_numpy()),
                    corr_grip_width=spearman(score, grip_w),
                    suite_mean={s: float(score[meta.suite == s].mean()) for s in sorted(meta.suite.unique())},
                    top_tasks=meta.assign(s=score).groupby("task").s.mean().nlargest(4).round(3).to_dict(),
                    top_frames=[dict(ep=int(meta.episode_index[i]), frame=int(meta.frame_index[i]),
                                     task=meta.task[i], progress=float(meta.progress[i]), act=float(score[i]))
                                for i in tops])
        if main in ("cam1", "cam2"):
            ci = 0 if main == "cam1" else 1
            sl = region == main
            card["mean_map"] = a[:, sl].mean(0).round(4).tolist()
            vmax = float(a[tops][:, sl].max()) if tops else 1.0
            tiles = [heat_tile(imgs[ci][i], a[i, sl], vmax) for i in tops]
            if tiles:
                W = Image.new("RGB", (168 * len(tiles) + 4 * (len(tiles) - 1), 168), (255, 255, 255))
                for t_i, t in enumerate(tiles):
                    W.paste(t, (t_i * 172, 0))
                W.save(out / "montages" / f"vlm{int(r.layer):02d}_f{int(r.feature)}.jpg", quality=80)
                # raw (no overlay) for context
                raw = Image.new("RGB", (168 * len(tops) + 4 * (len(tops) - 1), 168), (255, 255, 255))
                for t_i, i in enumerate(tops):
                    raw.paste(Image.fromarray(imgs[ci][i]).resize((168, 168)), (t_i * 172, 0))
                raw.save(out / "montages" / f"vlm{int(r.layer):02d}_f{int(r.feature)}_raw.jpg", quality=80)
        # text: which tokens
        ta = a[:, text_off:]  # (n_fr, lt)
        on = (ta > 0) & (tokm > 0)
        tok_stats: dict[int, list] = defaultdict(list)
        for fi, ti in zip(*np.nonzero(on), strict=True):
            tok_stats[int(tok[fi, ti])].append(float(ta[fi, ti]))
        n_tok = defaultdict(int)
        for fi, ti in zip(*np.nonzero(tokm > 0), strict=True):
            n_tok[int(tok[fi, ti])] += 1
        card["top_tokens"] = sorted(
            [dict(token=vocab.get(k_, str(k_)), mean=float(np.mean(v_)), n=len(v_), frac=len(v_) / n_tok[k_])
             for k_, v_ in tok_stats.items()], key=lambda d: -d["mean"] * d["frac"])[:8]
        if main == "text":
            tt = top_frames(reg_max["text"], args.top)
            ctx = []
            for i in tt:
                ids = tok[i][tokm[i] > 0]
                av = ta[i][tokm[i] > 0]
                words = [vocab.get(int(t_), "?") for t_ in ids]
                ctx.append(dict(task=meta.task[i], tokens=words, acts=av.round(3).tolist()))
            card["text_contexts"] = ctx
        cards.append(card)

    for j, r in sa.iterrows():
        a = ae[:, j].astype(np.float32)  # (n_fr, steps, 50)
        step_prof = a.mean((0, 2))
        pos_prof = a.mean((0, 1))
        kbest = int(step_prof.argmax())
        ak = a[:, kbest]  # (n_fr, 50)
        corr = {d: float(np.corrcoef(ak.ravel(), act[:, :, i].ravel())[0, 1]) if ak.std() > 0 else float("nan")
                for i, d in enumerate(ACT_DIMS)}
        cv = np.zeros((a.shape[1], len(ACT_DIMS)))  # corr(activation at step k, velocity at step k), per dim
        for k_ in range(a.shape[1]):
            x_ = a[:, k_].ravel()
            for i, _d in enumerate(ACT_DIMS):
                y_ = vel[:, k_, :, i].ravel()
                cv[k_, i] = np.corrcoef(x_, y_)[0, 1] if x_.std() > 0 and y_.std() > 0 else 0.0
        score = ak.mean(1)
        tops = top_frames(score, args.top)
        card = dict(stream="suf", layer=int(r.layer), feature=int(r.feature), name=f"AE{int(r.layer)} f{int(r.feature)}",
                    sum_ate=float(r.sum_ate), n_graphs=int(r.n_graphs),
                    graph_te={c[3:]: (None if pd.isna(r[c]) else float(r[c])) for c in sel.columns if c.startswith("te_")},
                    density=float((a > 0).mean()), step_profile=step_prof.round(4).tolist(),
                    pos_profile=pos_prof.round(4).tolist(), best_step=kbest, corr_action=corr,
                    corr_vel=cv.round(3).tolist(), corr_vel_max={d: float(cv[np.abs(cv[:, i]).argmax(), i])
                                                                 for i, d in enumerate(ACT_DIMS)},
                    corr_progress=spearman(score, meta.progress.to_numpy()), corr_grip_width=spearman(score, grip_w),
                    suite_mean={s: float(score[meta.suite == s].mean()) for s in sorted(meta.suite.unique())},
                    top_tasks=meta.assign(s=score).groupby("task").s.mean().nlargest(4).round(3).to_dict(),
                    top_frames=[dict(ep=int(meta.episode_index[i]), frame=int(meta.frame_index[i]),
                                     task=meta.task[i], progress=float(meta.progress[i]), act=float(score[i]))
                                for i in tops])
        tiles = [Image.fromarray(imgs[1][i]).resize((168, 168)) for i in tops]
        if tiles:
            W = Image.new("RGB", (168 * len(tiles) + 4 * (len(tiles) - 1), 168), (255, 255, 255))
            for t_i, t in enumerate(tiles):
                W.paste(t, (t_i * 172, 0))
            W.save(out / "montages" / f"ae{int(r.layer):02d}_f{int(r.feature)}_wrist.jpg", quality=80)
        cards.append(card)
    (out / "cards.json").write_text(json.dumps(cards, indent=1, ensure_ascii=False))
    log(f"analysis: {len(cards)} feature cards, montages in {out / 'montages'}")


if __name__ == "__main__":
    main()
