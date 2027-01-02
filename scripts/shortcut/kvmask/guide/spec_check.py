"""Spec v3 offline check (VLA-paper): C1 / C2 KV edits on the π0.5 action expert's read, no rollouts.

Frames = the wire observations of the kocam1_txtL16_17 frame-dump runs (l1617/frames: PP-O t0/6/7/8/9, PP-S t1/4,
PT-S t8, CF-S t9/12), per episode t = 0 (phase t0), up to `--pre` queries ending at the first-close query (pre) and
`--post` queries after it (post). Same noise per frame for every condition.
Regions (prefix: cam1 0:256, cam2 256:512, text from 768): sink = <bos> + last text token, tc = the other text tokens.
KV^dec = a second prefix pass with img -> tc and tc -> img blocked in the VLM (sinks open).
Conditions:
  base, ko_img, ko_wall, kow_vg_g075, kocam1_txtL16 (the vp_screen axis)
  C1b      read cam1 + cam2 + sink (tc masked, renormalised), K+ everywhere; L8-17 values: wrist V+ + .75 (V+ - Vdec),
           agentview 1.5 V+ - 1.15 Vdec, sinks V+
  C1b_n    C1b with the wrist value rescaled per token to |V+| (kow_vg's norm)
  C1b_tc0  C1b + tc read at every layer with values 0 and keys K+ (mass kept, no renormalisation)
  C1_tri   C1b + tc read at L8-17 with values 1.5 (V+ - Vdec), keys K+
  C2       C1_tri + per camera at L8-17: dK = K+ - Kdec minus its mean over the camera's patches,
           K = K+ + .5 dK^, rescaled per patch to |K+|
  C2w      kow_vg_g075 + the same K edit on cam2 at L8-17 (dK from Kdec)
Per condition, frame and expert layer 8-17 (mean over the 10 denoising steps, action rows, heads): attention mass on
cam2 / cam1 / sink / tc / suffix, attention output norm (before o_proj); for C2 / C2w also the in-layer effect of the
key edit (mass with K+ vs the edited K, same query) and the logit change q . dK_i * scale per camera, attention
weighted (p from K+) and uniform. Per frame: |dV|_F / |V+|_F per region and layer; the action chunk (first 5 actions,
7 dims). Writes frames.csv, layers.csv (per frame x condition x layer) and summary tables; see README.md.
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python spec_check.py --frames <l1617/frames> --out <spec_check>
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.argv, _argv = [sys.argv[0]], sys.argv  # smoke_pi parses its own argv at import
import smoke_pi  # noqa: E402,F401
from smoke_pi import guide_hooks as gh, load_any  # noqa: E402

sys.argv = _argv
from lerobot.utils.constants import OBS_STATE  # noqa: E402
from transformers.models.gemma import modeling_gemma as mg  # noqa: E402

BLOCK = {"base_set": {0: "PP-O", 6: "PP-O", 7: "PP-O", 8: "PP-O", 9: "PP-O", 1: "PP-S", 4: "PP-S"},
         "extra_set": {8: "PT-S", 9: "CF-S", 12: "CF-S"}}
REL_TASKS = {("PP-S", 1), ("PT-S", 8), ("CF-S", 9), ("CF-S", 12)}
ALL = list(range(18))
GL = list(range(8, 18))
DEC = [{"rows": "img", "cols": "tc"}, {"rows": "tc", "cols": "img"}]
REGS = ["cam2", "cam1", "sink", "tc"]


def frames(root: Path, pre: int, post: int, per_task: int) -> list[dict]:
    out = []
    for sub, bmap in BLOCK.items():
        cnt: dict = {}
        for f in sorted((root / sub).glob("*.npz")):
            z = np.load(f)
            seed = int(z["seed"])
            task, init = (seed // 100) % 100, seed % 100
            if task not in bmap or cnt.get(task, 0) >= per_task:
                continue
            cnt[task] = cnt.get(task, 0) + 1
            q = [int(x) for x in z["query"]]
            fcq = int(z["first_close_q"])
            ph = {q[0]: "t0"}
            if fcq >= 0:
                for x in [x for x in q if fcq - pre < x <= fcq]:
                    ph.setdefault(x, "pre")
                for x in [x for x in q if x > fcq][:post]:
                    ph.setdefault(x, "post")
            for j, qq in enumerate(q):
                if qq in ph:
                    out.append({"block": bmap[task], "task": task, "init": init, "q": qq, "phase": ph[qq],
                                "instruction": str(z["instruction"]), "image": z["image"][j], "image2": z["image2"][j],
                                "state": z["state"][j], "seed": seed})
    return out


# ---------------------------------------------------------------- cache edits
EDIT: dict = {}  # per condition run: {"dK": {L: (B, Hkv, P, D)}, "Kp": {L: ...}, "dv": {(reg, L): (B,)}}


def make_edit(kind: str):
    """kind: C1b | C1b_n | C1b_tc0 | C1_tri | C2 | C2w."""

    def f(cache, st, run_prefix, stats):
        dec = run_prefix(DEC)
        out = copy.deepcopy(cache)
        R = st["reg"]
        col = {r: R[r][:, None, :, None] for r in ("cam1", "cam2", "tc")}
        EDIT.clear()
        EDIT.update({"dK": {}, "Kp": {}, "dv": {}})
        for L in range(18):
            lay, dl = out.layers[L], dec.layers[L]
            vp, vd = lay.values.float(), dl.values.float()
            if L in GL:
                for r in ("cam2", "cam1", "tc"):
                    c = col[r].float()
                    EDIT["dv"][(r, L)] = (((vp - vd) * c).flatten(1).norm(dim=1)
                                          / ((vp * c).flatten(1).norm(dim=1) + 1e-6)).cpu()
            v = vp.clone()
            if kind != "C2w" and L in GL:
                vw = vp + 0.75 * (vp - vd)
                if kind == "C1b_n":
                    vw = vw * vp.norm(dim=-1, keepdim=True) / (vw.norm(dim=-1, keepdim=True) + 1e-6)
                v = torch.where(col["cam2"], vw, v)
                v = torch.where(col["cam1"], 1.5 * vp - 1.15 * vd, v)
                if kind in ("C1_tri", "C2"):
                    v = torch.where(col["tc"], 1.5 * (vp - vd), v)
            if kind == "C1b_tc0":
                v = torch.where(col["tc"], torch.zeros_like(v), v)
            lay.values = v.to(lay.values.dtype)
            if kind in ("C2", "C2w") and L in GL:
                kp, kd = lay.keys.float(), dl.keys.float()
                k = kp.clone()
                for r in (("cam1", "cam2") if kind == "C2" else ("cam2",)):
                    m = R[r][:, None, :, None].float()
                    dk = (kp - kd) * m
                    mu = dk.sum(2, keepdim=True) / m.sum(2, keepdim=True).clamp(min=1)
                    dkh = (dk - mu) * m
                    kr = kp + 0.5 * dkh
                    kr = kr * kp.norm(dim=-1, keepdim=True) / (kr.norm(dim=-1, keepdim=True) + 1e-6)
                    k = torch.where(m.bool(), kr, k)
                lay.keys = k.to(lay.keys.dtype)
                EDIT["dK"][L] = (lay.keys.float() - kp)
                EDIT["Kp"][L] = kp
        stats["edit_builds"] += 1
        return out

    return f


# ---------------------------------------------------------------- expert attention capture
CAP: dict = {"on": False}
_orig_eager = mg.eager_attention_forward


def _eager_cap(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    out, w = _orig_eager(module, query, key, value, attention_mask, scaling, dropout, **kw)
    L = getattr(module, "layer_idx", None)
    if CAP["on"] and module.config is CAP["ecfg"] and L in GL:
        st = gh._ZERO_STATE["st"]
        R, P = st["reg"], st["P"]
        wf = w.float()  # (B, H, S, P + S)
        acc = CAP["acc"]
        for r in REGS:
            m = R[r][:, None, None, :].float()
            acc[(r, L)] = acc.get((r, L), 0) + (wf[..., :P] * m).sum(-1).mean((1, 2)).cpu()
        acc[("suffix", L)] = acc.get(("suffix", L), 0) + wf[..., P:].sum(-1).mean((1, 2)).cpu()
        acc[("onorm", L)] = acc.get(("onorm", L), 0) + out.float().norm(dim=-1).mean((1, 2)).cpu()
        if L in EDIT.get("dK", {}):
            rep = query.shape[1] // key.shape[1]
            kp = EDIT["Kp"][L].repeat_interleave(rep, 1)  # (B, H, P, D)
            dk = EDIT["dK"][L].repeat_interleave(rep, 1)
            kfull = key.float().repeat_interleave(rep, 1).clone()
            kfull[..., :P, :] = kp
            qf = query.float()
            lg = qf @ kfull.transpose(-1, -2) * scaling
            if attention_mask is not None:
                lg = lg + attention_mask.float()
            pp = lg.softmax(-1)  # K+ probabilities, same query
            dl = (qf @ dk.transpose(-1, -2)) * scaling  # (B, H, S, P)
            for r in ("cam1", "cam2"):
                m = R[r][:, None, None, :].float()
                mp = (pp[..., :P] * m).sum(-1)
                acc[(f"k_mass_{r}_Kp", L)] = acc.get((f"k_mass_{r}_Kp", L), 0) + mp.mean((1, 2)).cpu()
                acc[(f"k_dlog_w_{r}", L)] = acc.get((f"k_dlog_w_{r}", L), 0) + (
                    (pp[..., :P] * dl * m).sum(-1) / mp.clamp(min=1e-9)).mean((1, 2)).cpu()
                acc[(f"k_dlog_u_{r}", L)] = acc.get((f"k_dlog_u_{r}", L), 0) + (
                    (dl * m).sum(-1) / m.sum(-1).clamp(min=1)).mean((1, 2)).cpu()
            acc[("k_suffix_Kp", L)] = acc.get(("k_suffix_Kp", L), 0) + pp[..., P:].sum(-1).mean((1, 2)).cpu()
        CAP["calls"][L] = CAP["calls"].get(L, 0) + 1
    return out, w


mg.eager_attention_forward = _eager_cap


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pre", type=int, default=2)
    ap.add_argument("--post", type=int, default=2)
    ap.add_argument("--per_task", type=int, default=20)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--conds", default="")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fr = frames(Path(a.frames), a.pre, a.post, a.per_task)
    if a.limit:
        fr = fr[: a.limit]
    print(len(fr), "frames", flush=True)
    Lp = load_any("openpi:pi05_libero", None, "libero_object", 5, "cuda")
    pol, pre = Lp.policy, Lp.pre
    CAP["ecfg"] = pol.model.paligemma_with_expert.gemma_expert.model.layers[0].self_attn.config
    C = json.load(open(HERE / "configs.json"))
    c1 = [{"region": "cam1", "layers": ALL}, {"region": "cam2", "layers": ALL}, {"region": "sink", "layers": ALL}]
    conds = {
        "base": {}, "ko_img": C["ko_img"], "ko_wall": C["ko_wall"], "kow_vg": C["kow_vg_g075"],
        "txtL16": C["kocam1_txtL16"],
        "C1b": {"keep_only": c1, "cache_edit": make_edit("C1b")},
        "C1b_n": {"keep_only": c1, "cache_edit": make_edit("C1b_n")},
        "C1b_tc0": {"keep_only": c1 + [{"region": "tc", "layers": ALL}], "cache_edit": make_edit("C1b_tc0")},
        "C1_tri": {"keep_only": c1 + [{"region": "tc", "layers": GL}], "cache_edit": make_edit("C1_tri")},
        "C2": {"keep_only": c1 + [{"region": "tc", "layers": GL}], "cache_edit": make_edit("C2")},
        "C2w": {**C["kow_vg_g075"], "cache_edit": make_edit("C2w")},
    }
    if a.conds:
        conds = {k: v for k, v in conds.items() if k in a.conds.split(",")}

    def batch(rs: list[dict]) -> dict:
        t = lambda k: torch.from_numpy(np.stack([r[k] for r in rs])).permute(0, 3, 1, 2).float() / 255  # noqa: E731
        return pre({"observation.images.image": t("image"), "observation.images.image2": t("image2"),
                    OBS_STATE: torch.from_numpy(np.stack([r["state"] for r in rs])).float(),
                    "task": [r["instruction"] for r in rs]})

    def noise_for(rs: list[dict]) -> torch.Tensor:
        gs = []
        for r in rs:
            g = torch.Generator().manual_seed(r["seed"] * 1000 + r["q"])
            gs.append(torch.randn((pol.config.chunk_size, pol.config.max_action_dim), generator=g))
        return torch.stack(gs).cuda()

    fh_f = open(out / "frames.csv", "w", newline="")
    fh_l = open(out / "layers.csv", "w", newline="")
    wf = wl = None
    acts: dict = {k: [] for k in conds}
    meta = []
    tok_checked = False
    for i in range(0, len(fr), a.bs):
        rs = fr[i:i + a.bs]
        b, nz = batch(rs), noise_for(rs)
        A, dvs = {}, {}
        for nm, spec in conds.items():
            h = gh.attach_guide(pol, spec)
            CAP.update({"on": True, "acc": {}, "calls": {}})
            EDIT.clear()
            with torch.inference_mode():
                pol.reset()
                o = pol.predict_action_chunk(b, noise=nz).float().cpu()
            CAP["on"] = False
            st = gh._ZERO_STATE["st"]
            if not tok_checked:
                tk = __import__("common").load_tokenizer()
                toks = b["observation.language.tokens"][0].cpu()
                off = st["P"] - toks.shape[0]
                sk = st["reg"]["sink"][0].nonzero()[:, 0].cpu()
                print("sink tokens:", [tk.decode([int(toks[j - off])]) for j in sk], "n_tc", int(st["reg"]["tc"][0].sum()),
                      flush=True)
                tok_checked = True
            pol._guide_detach()
            A[nm] = o
            if nm == "C1b":
                dvs = {k: v for k, v in EDIT["dv"].items()}
            n10 = {L: CAP["calls"].get(L, 1) for L in GL}
            for j, r in enumerate(rs):
                for L in GL:
                    row = {"i": i + j, "block": r["block"], "task": r["task"], "phase": r["phase"], "cond": nm,
                           "layer": L}
                    for k, v in CAP["acc"].items():
                        if k[1] == L:
                            row[k[0]] = float(v[j]) / n10[L]
                    if wl is None:
                        keys = ["i", "block", "task", "phase", "cond", "layer", *REGS, "suffix", "onorm",
                                *[f"k_{x}" for x in ("mass_cam1_Kp", "mass_cam2_Kp", "dlog_w_cam1", "dlog_u_cam1",
                                                    "dlog_w_cam2", "dlog_u_cam2", "suffix_Kp")],
                                "dv_cam2", "dv_cam1", "dv_tc"]
                        wl = csv.DictWriter(fh_l, fieldnames=keys, restval="")
                        wl.writeheader()
                    if nm == "C1b":
                        for rg in ("cam2", "cam1", "tc"):
                            row[f"dv_{rg}"] = float(dvs[(rg, L)][j])
                    wl.writerow(row)
        for j, r in enumerate(rs):
            row = {"i": i + j, "block": r["block"], "task": r["task"], "init": r["init"], "q": r["q"],
                   "phase": r["phase"], "rel": int((r["block"], r["task"]) in REL_TASKS)}
            for nm in conds:
                acts[nm].append(A[nm][j, :5, :7].numpy())
            if "ko_wall" in A and "txtL16" in A:
                aw, at = A["ko_wall"][j, :, :7].flatten(), A["txtL16"][j, :, :7].flatten()
                den = float(((at - aw) ** 2).sum())
                for nm in conds:
                    row[f"r_{nm}"] = float(((A[nm][j, :, :7].flatten() - aw) * (at - aw)).sum()) / den if den > 0 \
                        else float("nan")
            for x in ("C1b", "C1b_n", "C1_tri", "C1b_tc0", "C2", "C2w"):
                for y in ("base", "ko_img", "ko_wall", "kow_vg", "C1b", "C1_tri"):
                    if x in A and y in A and x != y:
                        row[f"d_{x}_{y}"] = float((A[x][j, :5, :7] - A[y][j, :5, :7]).norm())
            for y in ("ko_img", "ko_wall", "kow_vg"):
                if "base" in A and y in A:
                    row[f"d_base_{y}"] = float((A["base"][j, :5, :7] - A[y][j, :5, :7]).norm())
            if wf is None:
                wf = csv.DictWriter(fh_f, fieldnames=list(row))
                wf.writeheader()
            wf.writerow(row)
            meta.append(row)
        fh_f.flush()
        fh_l.flush()
        print(f"{i + len(rs)}/{len(fr)}", flush=True)
    fh_f.close()
    fh_l.close()
    np.savez_compressed(out / "actions5.npz", **{k: np.stack(v) for k, v in acts.items()})


if __name__ == "__main__":
    main()
