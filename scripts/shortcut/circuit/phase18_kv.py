"""Circuit tracing T078: KV-boundary VLM graphs — how a sentence writes its destination code into the wrist tokens.

Graphs: graph_a.py --kv-target 12,13,14:256-512 on the T076 graph frames (phase16/graphs1: 13 (object, candidate) ×
2 frames × sentences A (object source), B (destination source), C (candidate)). Target per frame:
J = Σ_{L=12..14, wrist tokens} ⟨v_L, d_L⟩, d = unit(mean_B v − v_A): the amount of B's wrist value code (T076 "wp").

summarize  per graph quality (identity, explained, error mass, mechanism shares), edge / output checks, and per
           frame-group (fam, cand, init):
  words    first-order input effects (e · ∂J/∂e) of the words C takes from each source sentence:
             dest  = words of C in every B and not in A (the destination phrase, e.g. "on", "stove")
             src   = words of C in A and in no B (the object, e.g. "cream", "cheese")
           in the A, B and C graphs; ratio dest(C) / dest(B) = is C's destination phrase read like B's
  sites    basis-free site totals S(L, region) = Σ (all features + error) · ∂J/∂y at VLM MLP L (T076): ΔS_X = S_X − S_A
           per layer band and region (text / wrist / agentview); C vs B
  flow     supernode flows in the kept graph (J units): input words / text features / wrist features by band → target
patch      causal layer curves on the same frames (live model, prefix only): with h_ℓ the residual at the input of VLM
           layer ℓ (0–12), for X ∈ {B, C}:
             wrist(ℓ) = J[A's run, wrist tokens replaced by X's at ℓ] − J_A          (code already in the wrist tokens)
             rest(ℓ)  = J[X's run, wrist tokens replaced by A's at ℓ] − J_A          (code still to be moved in after ℓ)
             text(ℓ)  = J[A's run, text tokens replaced by X's at ℓ, X's mask] − J_A (code carried by the text tokens)
             agent(ℓ) = J[A's run, agentview tokens replaced by X's at ℓ] − J_A
           in units of J_B − J_A. wrist(0) = 0 and rest(0) = J_X − J_A by construction.
           Destination-phrase swap (span from the first to the last word C shares with B only, same token ids in B
           and C): gain(ℓ) = (J[C's run, span residuals from B at ℓ] − J_C) / (J_B − J_C) and loss(ℓ) = (J_B −
           J[B's run, span from C at ℓ]) / (J_B − J_C); the same for C's object span (words C shares with A only)
           swapped with A's identical span. Attention: wrist queries' mean attention to each span per layer.
Usage: python phase18_kv.py summarize --run <dir> --out <dir>
       python phase18_kv.py patch --out <dir> --gpu 0
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

P16 = Path("/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase16")
BANDS = [(0, 3), (4, 7), (8, 11), (12, 13)]


def band(L: int) -> str:
    for a, b in BANDS:
        if a <= L <= b:
            return f"L{a}-{b}"
    return f"L{L}"


def words(s: str) -> set:
    return set(re.findall(r"[a-z]+", s.lower()))


def norm_lab(lab: str) -> str:
    return re.sub(r"[^a-z]", "", lab.lower())


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def summarize(args: argparse.Namespace) -> None:
    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    wire = pd.read_csv(args.wire).set_index("obs")
    plan = pd.read_csv(P16 / "graphs1/plan.csv").set_index("obs")
    cmp_ = pd.read_csv(P16 / "graphs1/compare.csv")[["fam", "init", "cand", "follow_k0"]]
    pc = pd.read_csv(P16 / "run1/per_candidate.csv")[["cand", "new10"]]
    cinstr = {(r.fam, r.cand, int(r.init)): r.instr for r in plan[plan.role == "C"].itertuples()}
    rows, wrows, srows, frows = [], [], [], []
    for f in sorted((run / "graphs").glob("o*_k0_kv.json"), key=lambda p_: int(p_.name.split("_")[0][1:])):
        g = json.loads(f.read_text())
        info = g["info"]
        oi = int(info["obs"])
        pl, wr = plan.loc[oi], wire.loc[oi]
        role = pl.role
        m = info.get("mech") or {}
        rows.append(dict(obs=oi, fam=pl.fam, cand=pl.cand, init=int(pl.init), role=role, instr=wr.instr,
                         J=info["J"], J_A=info["kv"]["J_A"], J_B=info["kv"]["J_B"], wp=info["kv"]["wp"],
                         norm_dBA=info["kv"]["norm_dBA"], ident=info["identity_rel_max"],
                         explained=info["explained_vlm"], sel_share=info["sel_te_share_vlm"],
                         **{f"mass_{k}": v for k, v in info["feat_edge_mass"].items()},
                         **{f"{k}_{p}": m[k][p] for k in ("vlm>vlm", "vlm>out", "in>vlm", "in>out") if k in m
                            for p in ("qk_vlm", "size", "frozen")}))
        # words
        wc = words(cinstr[(pl.fam, pl.cand, int(pl.init))])  # words C takes from B only / from A only
        dest = wc & set.intersection(*[words(s) for s in str(wr.instr_b).split("|")]) - words(wr.instr_a)
        src = wc & words(wr.instr_a) - set.union(*[words(s) for s in str(wr.instr_b).split("|")])
        te = {"dest": 0.0, "src": 0.0, "other_text": 0.0}
        for t in g["tokens"]:
            w_ = norm_lab(t["label"])
            te["dest" if w_ in dest else "src" if w_ in src else "other_text"] += t["te"]
        img = sum(n["te"] for n in g["nodes"] if n["kind"] == "in" and n["label"].startswith("cam"))
        wrows.append(dict(obs=oi, fam=pl.fam, cand=pl.cand, init=int(pl.init), role=role,
                          dest_words=" ".join(sorted(dest)), src_words=" ".join(sorted(src)),
                          te_dest=te["dest"], te_src=te["src"], te_other=te["other_text"], te_img_top=img))
        # site totals by layer band and region
        for r in g["site_region"]:
            srows.append(dict(obs=oi, fam=pl.fam, cand=pl.cand, init=int(pl.init), role=role, layer=r["layer"],
                              band=band(r["layer"]), region=r["group"], S=r["te_feat"] + r["te_err"],
                              S_feat=r["te_feat"]))
        # supernode flows over kept edges (J units)
        nodes = {n["id"]: n for n in g["nodes"]}

        def sn(n: dict) -> str:
            if n["kind"] == "in":
                if n["label"].startswith("cam"):
                    return "img " + n["label"].split()[0]
                w_ = norm_lab(n["label"])
                return "word dest" if w_ in dest else "word src" if w_ in src else "word other"
            if n["kind"] == "inrest":
                return "other tokens"
            if n["kind"] == "feat":
                reg = {"cam1": "agentview", "cam2": "wrist", "text": "text"}.get(n["group"], n["group"])
                return f"{reg} {band(n['layer'])}"
            return f"{n['kind']} {band(n['layer'])}"

        for e in g["edges"]:
            s_ = sn(nodes[e["src"]])
            t_ = "target" if e["dst"] == "out" else sn(nodes[e["dst"]])
            frows.append(dict(obs=oi, role=role, fam=pl.fam, cand=pl.cand, init=int(pl.init), src=s_, dst=t_,
                              w=e["w"]))
    G = pd.DataFrame(rows)
    W = pd.DataFrame(wrows)
    S = pd.DataFrame(srows)
    Fl = pd.DataFrame(frows)
    G.to_csv(out / "graphs.csv", index=False)
    W.to_csv(out / "words.csv", index=False)
    S.to_csv(out / "sites.csv", index=False)
    Fl.groupby(["obs", "role", "fam", "cand", "init", "src", "dst"]).w.sum().reset_index().to_csv(out / "flows.csv",
                                                                                                  index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    print("graph quality by role (median)")
    print(G.groupby(G.role.str[0])[["ident", "explained", "sel_share", "mass_out", "mass_feat", "mass_err",
                                    "mass_rest"]].median().round(3).to_string())
    mc = [c for c in G.columns if c.split("_")[0] in ("vlm>vlm", "vlm>out", "in>vlm", "in>out")]
    print("mechanism shares (signed, median over graphs)")
    print(G[mc].median().round(3).to_string())
    for nm in ("edge_checks", "output_checks"):
        if not (run / f"{nm}.csv").exists():
            continue
        c = pd.read_csv(run / f"{nm}.csv")
        print(nm)
        print(c.groupby("scale").apply(lambda d: pd.Series(dict(
            n=len(d), spearman=spearman(d.pred.abs().to_numpy(), d.actual.abs().to_numpy()),
            pearson=float(np.corrcoef(d.pred, d.actual)[0, 1]),
            slope=float(np.polyfit(d.pred, d.actual, 1)[0]))), include_groups=False).round(3).to_string())

    # ---------------- per frame-group table
    key = ["fam", "cand", "init"]
    C = G[G.role == "C"].set_index(key)
    grp = C[["J_A", "J_B", "J", "wp", "norm_dBA"]].rename(columns={"J": "J_C"})
    Wi = W.copy()
    Wi["r"] = Wi.role.str[0]
    piv = Wi.groupby([*key, "r"])[["te_dest", "te_src", "te_other"]].mean().unstack("r")
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    grp = grp.join(piv)
    grp["dest_ratio"] = grp.te_dest_C / grp.te_dest_B
    grp["dJ_B"] = grp.J_B - grp.J_A
    grp["dest_C_share"] = grp.te_dest_C / grp.dJ_B
    grp["src_C_share"] = grp.te_src_C / grp.dJ_B
    grp["dest_B_share"] = grp.te_dest_B / grp.dJ_B
    grp["src_A_share"] = grp.te_src_A / grp.dJ_B
    grp = grp.reset_index().merge(cmp_, on=key, how="left").merge(pc, on="cand", how="left")
    grp["dest_words"] = [W[(W.fam == r.fam) & (W.cand == r.cand) & (W.init == r.init)].dest_words.iloc[0]
                         for r in grp.itertuples()]
    grp["src_words"] = [W[(W.fam == r.fam) & (W.cand == r.cand) & (W.init == r.init)].src_words.iloc[0]
                        for r in grp.itertuples()]
    grp.to_csv(out / "groups.csv", index=False)
    print("per frame-group: wp (C's share of B's wrist code), word effects in J_B − J_A units")
    print(grp[[*key, "wp", "follow_k0", "new10", "dest_B_share", "dest_C_share", "dest_ratio", "src_C_share",
               "src_A_share", "dest_words", "src_words"]].round(2).to_string())
    for c in ("dest_ratio", "dest_C_share", "src_C_share", "dest_B_share"):
        print(f"Spearman(wp, {c}) = {spearman(grp.wp.to_numpy(), grp[c].to_numpy()):.2f}  "
              f"(follow {spearman(grp.follow_k0.to_numpy(), grp[c].to_numpy()):.2f})")

    # ---------------- sites: ΔS_X = S_X − S_A by band × region, in J_B − J_A units
    S["r"] = S.role.str[0]
    sb = S.groupby([*key, "r", "band", "region"]).S.sum().unstack("r")
    sb = sb.join(grp.set_index(key)[["dJ_B", "wp"]], on=key)
    sb["dB"] = (sb.B - sb.A) / sb.dJ_B
    sb["dC"] = (sb.C - sb.A) / sb.dJ_B
    sb = sb.reset_index()
    sb.to_csv(out / "site_bands.csv", index=False)
    sb["ok"] = np.where(sb.wp >= 0.6, "wp≥0.6", "wp<0.6")
    print("site totals ΔS (X − A) / (J_B − J_A) by band × region, median over frame-groups")
    print(sb[sb.region != "cam3"].groupby(["ok", "region", "band"])[["dB", "dC"]].median().round(2).unstack("ok")
          .to_string())

    # ---------------- flows into the target
    fl = pd.read_csv(out / "flows.csv")
    fl["r"] = fl.role.str[0]
    ft = fl[fl.dst == "target"].groupby([*key, "r", "src"]).w.sum().unstack("r")
    ft = ft.join(grp.set_index(key)[["dJ_B", "wp"]], on=key)
    for r_ in ("B", "C"):
        if r_ in ft:
            ft["d" + r_] = (ft[r_] - ft.A.fillna(0)) / ft.dJ_B
    ft = ft.reset_index()
    ft.to_csv(out / "flows_target.csv", index=False)
    ft["ok"] = np.where(ft.wp >= 0.6, "wp≥0.6", "wp<0.6")
    print("direct flows into the target (kept edges), (X − A) / (J_B − J_A), median")
    print(ft.groupby(["ok", "src"])[["dB", "dC"]].median().round(2).unstack("ok").to_string())


def run_from(parts: Any, h: Any, m4: Any, ps: Any, start: int, kv: dict, rec: dict | None = None) -> float:
    """VLM prefix from the residual h at the input of layer `start` (live model); returns Σ ⟨v_L, d_L⟩ over kv layers.
    rec: residual at the input of every layer (and the value rows) when given."""
    import torch
    from lrm import _heads, _inv_rms, _merge, _norm_plain
    from transformers.models.gemma.modeling_gemma import apply_rotary_pos_emb, repeat_kv

    lm = parts.lm
    cos, sin = lm.rotary_emb(h, ps)
    a_, b_ = kv["pos"]
    acc = 0.0
    for i in range(start, max(kv["layers"]) + 1):
        layer = lm.layers[i]
        att = layer.self_attn
        if rec is not None:
            rec[i] = h
        x = _norm_plain(layer.input_layernorm, h, _inv_rms(h, layer.input_layernorm.eps))
        q, kk, v = (_heads(pj, x, att.head_dim) for pj in (att.q_proj, att.k_proj, att.v_proj))
        q, kk = apply_rotary_pos_emb(q, kk, cos, sin)
        sc = torch.matmul(q, repeat_kv(kk, att.num_key_value_groups).transpose(2, 3)) * att.scaling
        pr = torch.softmax(sc + m4, dim=-1, dtype=torch.float32)
        if rec is not None:
            rec[("att", i)] = pr[0, :, a_:b_].mean((0, 1))  # wrist queries' mean attention over keys
        h = h + att.o_proj(_merge(torch.matmul(pr, repeat_kv(v, att.num_key_value_groups))))
        if i in kv["layers"]:
            vv = v[0].transpose(0, 1)[a_:b_].reshape(b_ - a_, -1)
            if rec is not None:
                rec[("v", i)] = vv
            if kv.get("d") is not None:
                acc += float((vv * kv["d"][i]).sum())
        if i == max(kv["layers"]):
            break
        ln2 = layer.post_attention_layernorm
        h = h + layer.mlp(_norm_plain(ln2, h, _inv_rms(h, ln2.eps)))
    return acc


def patch(args: argparse.Namespace) -> None:
    here = Path(__file__).resolve().parent
    for p_ in (str(here), str(here.parent), str(here.parent / "sae"), str(here.parent / "train")):
        if p_ not in sys.path:
            sys.path.insert(0, p_)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    from collect import gpu_lock, resolve_model
    from lrm import Parts, prefix_masks

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    wire = pd.read_csv(args.wire)
    plan = pd.read_csv(P16 / "graphs1/plan.csv")
    wire = wire.merge(plan[["obs", "fam", "cand", "init", "role"]], on="obs")
    kv_layers = [int(x) for x in args.layers.split(",")]
    wpos, tpos0 = (256, 512), 768
    rows = []
    with ExitStack() as stack, torch.no_grad():
        gpu_lock(stack, [args.gpu], allow_any=True)
        from common import load_policy

        m = resolve_model(args.model, Path(args.out_root))
        policy, pre, _post, _ep, _epo, tokenizer, _ = load_policy("pi05", m["ckpt"], "libero_spatial", 10, "cuda",
                                                                  m["adapter"])
        model = policy.model
        model.to(torch.float32)
        model.paligemma_with_expert.precision = torch.float32
        parts = Parts.from_model(model)
        for (fam, cand, init), g in wire.groupby(["fam", "cand", "init"], sort=False):
            r0 = g.iloc[0]
            wz = np.load(r0.file)
            fr = int(r0.call)
            base = {"observation.images.image": torch.from_numpy(wz["image"][fr]).permute(2, 0, 1).float().div(255)[None],
                    "observation.images.image2": torch.from_numpy(wz["image2"][fr]).permute(2, 0, 1).float()
                    .div(255)[None],
                    "observation.state": torch.from_numpy(wz["state"][fr]).float()[None]}

            def prefix(instr: str) -> tuple:
                ob = pre({**base, "task": [instr]})
                im, ma = policy._preprocess_images(ob)
                pe, pp, pa = model.embed_prefix(im, ma, ob["observation.language.tokens"],
                                                ob["observation.language.attention_mask"])
                m4, ps = prefix_masks(pp, pa)
                tk = ob["observation.language.tokens"][0]
                tk = tk[ob["observation.language.attention_mask"][0].bool()].tolist()
                return pe.float(), m4, ps, tk

            sents = {"A": str(r0.instr_a)}
            for j, sb in enumerate(str(r0.instr_b).split("|")):
                sents[f"B{j}"] = sb
            sents["C"] = str(g[g.role == "C"].instr.iloc[0])
            P, H = {}, {}
            for nm, sx in sents.items():
                P[nm] = prefix(sx)
                H[nm] = {}
                run_from(parts, P[nm][0], P[nm][1], P[nm][2], 0, dict(layers=kv_layers, pos=wpos), rec=H[nm])
            bn = [nm for nm in sents if nm.startswith("B")]
            dv = {L: torch.stack([H[b][("v", L)] for b in bn]).mean(0) - H["A"][("v", L)] for L in kv_layers}
            nrm = float(torch.sqrt(sum((dv[L] ** 2).sum() for L in kv_layers)))
            kv = dict(layers=kv_layers, pos=wpos, d={L: dv[L] / nrm for L in kv_layers})
            J = {nm: run_from(parts, P[nm][0], P[nm][1], P[nm][2], 0, kv) for nm in sents}
            dJB = float(np.mean([J[b] for b in bn])) - J["A"]

            def span(nm: str, wset: set) -> list:
                labs = [norm_lab(tokenizer.decode([t_])) for t_ in P[nm][3]]
                hit = [j_ for j_, l_ in enumerate(labs) if l_ in wset]
                return list(range(hit[0], hit[-1] + 1)) if hit else []

            wC = words(sents["C"])
            dest_w = wC & set.intersection(*[words(sents[b]) for b in bn]) - words(sents["A"])
            src_w = wC & words(sents["A"]) - set.union(*[words(sents[b]) for b in bn])
            spans = {nm: (span(nm, dest_w), span(nm, src_w)) for nm in sents}

            def tail(nm: str) -> list:  # ", State: …;\nAction: " after the sentence (identical tokens for every X)
                labs = [norm_lab(tokenizer.decode([t_])) for t_ in P[nm][3]]
                j0 = labs.index("state") - 1
                return list(range(j0, len(labs)))

            def head(nm: str) -> list:  # "<bos>Task:" before the sentence
                labs = [norm_lab(tokenizer.decode([t_])) for t_ in P[nm][3]]
                return list(range(0, labs.index("task") + 2))

            tails = {nm: tail(nm) for nm in sents}
            heads = {nm: head(nm) for nm in sents}
            for ell in range(0, max(kv_layers) - 1):
                for nm in sents:
                    at_ = H[nm][("att", ell)]
                    ds_, ss_ = spans[nm]
                    rows.append(dict(fam=fam, cand=cand, init=int(init), X=nm[0], Xname=nm, layer=ell, kind="att",
                                     att_dest=float(at_[[tpos0 + j_ for j_ in ds_]].sum()) if ds_ else np.nan,
                                     att_src=float(at_[[tpos0 + j_ for j_ in ss_]].sum()) if ss_ else np.nan,
                                     att_tail=float(at_[[tpos0 + j_ for j_ in tails[nm]]].sum()),
                                     att_head=float(at_[[tpos0 + j_ for j_ in heads[nm]]].sum()),
                                     att_text=float(at_[tpos0:].sum()), att_cam1=float(at_[:256].sum())))
            def diff_seg(x: str, y: str) -> tuple | None:  # differing middle token segment of two sentences
                tx, ty = P[x][3], P[y][3]
                i0 = 0
                while i0 < min(len(tx), len(ty)) and tx[i0] == ty[i0]:
                    i0 += 1
                i1 = 0
                while i1 < min(len(tx), len(ty)) - i0 and tx[-1 - i1] == ty[-1 - i1]:
                    i1 += 1
                sx, sy = list(range(i0, len(tx) - i1)), list(range(i0, len(ty) - i1))
                return (sx, sy) if sx and len(sx) == len(sy) else None

            for x, y in (("C", "A"), ("A", "C"), *((b, "A") for b in bn), *(("A", b) for b in bn)):
                seg = diff_seg(x, y)
                if seg is None:
                    continue
                sx, sy = seg
                for ell in range(0, max(kv_layers) - 1):
                    hx = H[x][ell].clone()
                    hx[:, [tpos0 + j_ for j_ in sx]] = H[y][ell][:, [tpos0 + j_ for j_ in sy]]
                    jx = run_from(parts, hx, P[x][1], P[x][2], ell, kv)
                    rows.append(dict(fam=fam, cand=cand, init=int(init), X=x[0], Xname=f"{x}<{y}", layer=ell,
                                     kind="diffswap", n_tok=len(sx), J_A=J["A"], J_X=J[x], dJB=dJB,
                                     moved=(J[x] - jx) / (J[x] - J[y]),
                                     words=" ".join(tokenizer.decode([P[x][3][j_]]) for j_ in sx)))
            for b in bn:
                dJC = J[b] - J["C"]
                for which, (sC, sO), other in (("dest", (spans["C"][0], spans[b][0]), b),
                                               ("src", (spans["C"][1], spans["A"][1]), "A"),
                                               ("tail", (tails["C"], tails[b]), b),
                                               ("head", (heads["C"], heads[b]), b),
                                               ("tail+dest", (tails["C"] + spans["C"][0], tails[b] + spans[b][0]), b)):
                    if not sC or [P["C"][3][j_] for j_ in sC] != [P[other][3][j_] for j_ in sO]:
                        continue
                    for ell in range(0, max(kv_layers) - 1):
                        hc = H["C"][ell].clone()
                        hc[:, [tpos0 + j_ for j_ in sC]] = H[other][ell][:, [tpos0 + j_ for j_ in sO]]
                        ho = H[other][ell].clone()
                        ho[:, [tpos0 + j_ for j_ in sO]] = H["C"][ell][:, [tpos0 + j_ for j_ in sC]]
                        jc = run_from(parts, hc, P["C"][1], P["C"][2], ell, kv)
                        jo = run_from(parts, ho, P[other][1], P[other][2], ell, kv)
                        rows.append(dict(fam=fam, cand=cand, init=int(init), X="C", Xname=f"C<{other}", layer=ell,
                                         kind="swap_" + which, n_tok=len(sC), J_A=J["A"], J_X=J["C"], dJB=dJB,
                                         wp_X=(J["C"] - J["A"]) / dJB,
                                         gain=(jc - J["C"]) / dJB, loss=(J[other] - jo) / dJB, gap=dJC / dJB))
            for X in [*bn, "C"]:
                same_len = bool(torch.equal(P[X][1], P["A"][1]))
                for ell in range(0, max(kv_layers) - 1):
                    hA, hX = H["A"][ell], H[X][ell]
                    hw = hA.clone()
                    hw[:, wpos[0]:wpos[1]] = hX[:, wpos[0]:wpos[1]]
                    hr = hX.clone()
                    hr[:, wpos[0]:wpos[1]] = hA[:, wpos[0]:wpos[1]]
                    ht = hA.clone()
                    ht[:, tpos0:] = hX[:, tpos0:]
                    ha = hA.clone()
                    ha[:, :256] = hX[:, :256]
                    rows.append(dict(
                        fam=fam, cand=cand, init=int(init), X=X[0], Xname=X, layer=ell, kind="curve", same_len=same_len,
                        agent=(run_from(parts, ha, P["A"][1], P["A"][2], ell, kv) - J["A"]) / dJB,
                        J_A=J["A"], J_X=J[X], dJB=dJB, wp_X=(J[X] - J["A"]) / dJB,
                        wrist=(run_from(parts, hw, P["A"][1], P["A"][2], ell, kv) - J["A"]) / dJB,
                        rest=(run_from(parts, hr, P[X][1], P[X][2], ell, kv) - J["A"]) / dJB,
                        text=(run_from(parts, ht, P[X][1], P[X][2], ell, kv) - J["A"]) / dJB))
            print(f"{fam} {cand} i{init}: wp_C {(J['C'] - J['A']) / dJB:.2f}", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(out / "curves.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    wpc = R[(R.kind == "curve") & (R.X == "C")].groupby(["fam", "cand", "init"]).wp_X.first().rename("wpC")
    R = R.join(wpc, on=["fam", "cand", "init"])
    R["ok"] = np.where(R.wpC >= 0.6, "wp≥0.6", "wp<0.6")
    cu = R[R.kind == "curve"]
    print(cu.groupby(["ok", "X", "layer"])[["wrist", "rest", "text", "agent"]].median().round(2)
          .unstack(["ok", "X"]).to_string())
    sw = R[R.kind.str.startswith("swap")]
    print("phrase swaps (J_B − J_A units; gap = (J_B − J_C)/(J_B − J_A))")
    print(sw.groupby(["kind", "ok", "layer"])[["gain", "loss", "gap"]].median().round(2).unstack(["kind", "ok"])
          .to_string())
    print("groups with swaps:", sw.groupby("kind").apply(lambda d: d[["fam", "cand", "init"]].drop_duplicates()
                                                         .shape[0], include_groups=False).to_dict())
    ds = R[R.kind == "diffswap"].copy()
    ds["pair"] = ds.Xname.str.replace(r"B\d", "B", regex=True)
    print("differing-segment swap: share of J_X − J_Y still carried by the segment's own tokens at layer ℓ")
    print(ds.groupby(["pair", "layer"]).moved.median().round(2).unstack("pair").to_string())
    print("n groups per pair:", ds[ds.layer == 0].groupby("pair").size().to_dict())
    at = R[R.kind == "att"]
    print("wrist → span attention (mean over wrist queries and heads)")
    print(at.groupby(["ok", "X", "layer"])[["att_dest", "att_src", "att_tail", "att_head", "att_text", "att_cam1"]]
          .median().round(3)
          .unstack(["ok", "X"]).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("--run", required=True)
    s.add_argument("--wire", default="/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase18/wire_kv.csv")
    s.add_argument("--out", required=True)
    pt = sub.add_parser("patch")
    pt.add_argument("--out", required=True)
    pt.add_argument("--gpu", type=int, default=0)
    pt.add_argument("--layers", default="12,13,14")
    pt.add_argument("--wire", default="/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase18/wire_kv.csv")
    pt.add_argument("--model", default="pi05lib")
    pt.add_argument("--out-root", default=os.environ.get("SC_OUT_ROOT", "/outputs/VLA-shortcut-exps"))
    args = ap.parse_args()
    summarize(args) if args.cmd == "summarize" else patch(args)


if __name__ == "__main__":
    main()
