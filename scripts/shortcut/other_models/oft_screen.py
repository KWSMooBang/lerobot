"""T098: open-loop KV / residual patching screen for OpenVLA-OFT (LIBERO combined checkpoint, L1 regression head).

Same pairs, frames and metric as the π0.5 / MolmoAct2 / GR00T screens (phase30 / T095 / T096 / T097): each frame is
a policy-call observation (agentview + wrist 256², 8-d state) of a π0.5 rollout of instruction A; rows differ only
in the instruction. proj = <a_X - a_A, a_B - a_A> / |a_B - a_A|^2 on the normalized 8x7 action chunk. OFT's L1 head
is deterministic, so there is no noise / denoising axis.

OFT layout (one forward of Llama-2 7B, 32 layers, fully bidirectional attention):
  [BOS 0][primary image 1-256][wrist 257-512][proprio 513][text 514.. "In: What action should the robot take to
  <instr>?\nOut:" + 29871][56 zero-embedding action placeholders][</s>]
The L1 head reads the final hidden states of the 56 placeholders. Since attention is bidirectional, image tokens see
the text, so the instruction can reach the action tokens directly or through the image / proprio tokens.

Patching: run A (and each B) once and record per-layer pre-RoPE K, V and layer inputs. A patched row runs A's
sequence; at the chosen layers, queries in scope ("act" = the 56 placeholders, "all" = every token) stop reading A's
keys in the region and read B's region keys instead (keys appended to the sequence, per-row additive masks). B's
keys are rotated at their B position + (act0_A - act0_B), i.e. at the same offset from the action tokens as in B's
own run, so patching the whole context (ctx) reproduces B exactly. part k / v: appended keys carry B's K with the
row's own V at the region (k), or the row's own K with B's V (v). Residual conditions overwrite the input hidden state
of an equal-length region at one layer with B's and let the forward continue.

Run with the OFT venv (/data0/woosung/vla_models/venv_oft). Frames come from frames.json, written by the sc-layout
python (phase26_screen.frames_for), since that venv has no lerobot.

Usage: venv_oft/bin/python oft_screen.py --root <phase38_oft> --gpu 6 [--shard k --nshard n] [--limit-a 1 ...]
"""

import argparse
import csv
import gzip
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
OFT_ROOT = "/data0/woosung/vla_models/src/openvla-oft"
CKPT = "/data0/woosung/vla_models/ckpt_oft/openvla-7b-oft-finetuned-libero-spatial-object-goal-10"

N_LAYERS = 32
BANDS = {"all": range(32), "L0-7": range(0, 8), "L8-15": range(8, 16), "L16-23": range(16, 24),
         "L24-31": range(24, 32)}
ACT_REGIONS = ("ctx", "img", "img1", "wrist", "prop", "bos", "text", "pre", "instr", "post", "stop")


def conditions() -> list[tuple[str, str, str, tuple, str]]:
    """(name, kind, region, layers, part/scope): kind kv -> part in kv/k/v, scope act/all; kind res -> residual."""
    C: list[tuple[str, str, str, tuple, str]] = [("none", "kv", "ctx", (), "kv:act")]
    for rg in ACT_REGIONS:
        for b, lays in BANDS.items():
            C.append((f"kv_{rg}_{b}@act", "kv", rg, tuple(lays), "kv:act"))
    for rg in ("img", "prop", "text", "instr", "post"):
        for b, lays in BANDS.items():
            C.append((f"kv_{rg}_{b}@all", "kv", rg, tuple(lays), "kv:all"))
    for rg in ("img", "prop", "post"):
        for part in ("k", "v"):
            for b, lays in BANDS.items():
                C.append((f"{part}_{rg}_{b}@act", "kv", rg, tuple(lays), f"{part}:act"))
    for rg in ("instr", "img", "post"):
        for L in range(N_LAYERS):
            C.append((f"kv_{rg}_L{L}@act", "kv", rg, (L,), "kv:act"))
        for L in range(0, N_LAYERS, 4):
            C.append((f"kv_{rg}_ge{L}@act", "kv", rg, tuple(range(L, N_LAYERS)), "kv:act"))
            C.append((f"kv_{rg}_le{L + 3}@act", "kv", rg, tuple(range(0, L + 4)), "kv:act"))
    for rg in ("img", "img1", "wrist", "prop", "post"):
        for L in range(0, N_LAYERS, 2):
            C.append((f"res_{rg}_L{L}", "res", rg, (L,), ""))
    return C


def run(args: argparse.Namespace) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    sys.argv = [sys.argv[0] + "_libero"]  # prismatic.vla.constants picks the LIBERO constants from argv
    sys.path.insert(0, OFT_ROOT)
    os.chdir(OFT_ROOT)
    from dataclasses import dataclass

    import numpy as np
    import torch
    import torch.nn.functional as F
    from experiments.robot.openvla_utils import (get_action_head, get_processor, get_proprio_projector, get_vla,
                                                 normalize_proprio, prepare_images_for_vla,
                                                 resize_image_for_policy)
    from transformers.models.llama import modeling_llama as ml

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    @dataclass
    class Cfg:
        pretrained_checkpoint: str = CKPT
        use_l1_regression: bool = True
        use_diffusion: bool = False
        use_film: bool = False
        num_images_in_input: int = 2
        use_proprio: bool = True
        center_crop: bool = True
        load_in_8bit: bool = False
        load_in_4bit: bool = False
        lora_rank: int = 32
        num_diffusion_steps_train: int = 50
        num_diffusion_steps_inference: int = 50
        unnorm_key: str = "libero_goal_no_noops"

    cfg = Cfg()
    vla = get_vla(cfg)
    proc = get_processor(cfg)
    head = get_action_head(cfg, vla.llm_dim)
    pp = get_proprio_projector(cfg, vla.llm_dim, 8)
    lm = vla.language_model
    layers = lm.model.layers
    assert len(layers) == N_LAYERS
    tok = proc.tokenizer
    H, D = layers[0].self_attn.num_heads, layers[0].self_attn.head_dim
    assert layers[0].self_attn.num_key_value_groups == 1

    root = Path(args.root)
    out = root / args.out_name
    out.mkdir(parents=True, exist_ok=True)
    groups = json.loads((root / "frames.json").read_text())
    if args.pair_ids:
        keep = set(args.pair_ids.split(","))
        for g in groups:
            g["pairs"] = [p for p in g["pairs"] if p["id"] in keep]
        groups = [g for g in groups if g["pairs"]]
    groups = groups[args.shard :: args.nshard]
    if args.limit_a:
        groups = groups[: args.limit_a]
    CONDS = conditions()
    log(f"{len(groups)} groups, {len(CONDS)} conditions")

    # ---------------- attention / layer hooks ----------------
    ST: dict[str, Any] = {"mode": "off"}
    orig_forward = ml.LlamaSdpaAttention.forward

    def attn_forward(self: Any, hidden_states: Any, attention_mask: Any = None, position_ids: Any = None,
                     past_key_value: Any = None, output_attentions: bool = False, use_cache: bool = False,
                     cache_position: Any = None, **kw: Any) -> Any:
        if ST["mode"] == "off":
            return orig_forward(self, hidden_states, attention_mask, position_ids, past_key_value,
                                output_attentions, use_cache, cache_position)
        L = self.layer_idx
        b, S, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(b, S, H, D).transpose(1, 2)
        k = self.k_proj(hidden_states).view(b, S, H, D).transpose(1, 2)
        v = self.v_proj(hidden_states).view(b, S, H, D).transpose(1, 2)
        cos, sin = self.rotary_emb(v, position_ids)
        qr, kr = ml.apply_rotary_pos_emb(q, k, cos, sin)
        if ST["mode"] == "record":
            ST["rec"]["k"][L] = k[0].clone()
            ST["rec"]["v"][L] = v[0].clone()
            if ST.get("mass") is not None:  # attention mass of the action queries per region (A's clean run)
                a0 = ST["act0"]
                w = torch.softmax((qr[0, :, a0:a0 + 56].float() @ kr[0].float().transpose(-1, -2)) / math.sqrt(D),
                                  -1).mean((0, 1))
                ST["mass"][L] = {rg: float(w[idx].sum()) for rg, idx in ST["mass_regions"].items()}
            o = F.scaled_dot_product_attention(qr, kr, v, attn_mask=None, is_causal=False)
        else:
            ops = ST["ops"].get(L)
            if not ops:
                o = F.scaled_dot_product_attention(qr, kr, v, attn_mask=None, is_causal=False)
            else:
                R = max(len(op["iB"]) for op in ops)
                ek = torch.zeros(b, H, R, D, device=k.device, dtype=k.dtype)
                ev = torch.zeros_like(ek)
                epos = torch.zeros(b, R, device=k.device, dtype=torch.long)
                mask = torch.zeros(b, 1, S, S + R, device=k.device, dtype=qr.dtype)
                mask[:, :, :, S:] = float("-inf")
                for op in ops:
                    r, iA, iB, j, part, qs = op["row"], op["iA"], op["iB"], op["j"], op["part"], op["qs"]
                    n = len(iB)
                    rec = ST["recs"][j]
                    if part == "kv":
                        ek[r, :, :n], ev[r, :, :n] = rec["k"][L][:, iB], rec["v"][L][:, iB]
                        epos[r, :n] = iB + ST["delta"][j]
                    elif part == "k":
                        ek[r, :, :n], ev[r, :, :n] = rec["k"][L][:, iB], v[r, :, iA]
                        epos[r, :n] = iB + ST["delta"][j]
                    else:
                        ek[r, :, :n], ev[r, :, :n] = k[r, :, iA], rec["v"][L][:, iB]
                        epos[r, :n] = iA
                    mask[r, 0, qs[:, None], iA[None, :]] = float("-inf")
                    mask[r, 0, qs, S:S + n] = 0.0
                c2, s2 = self.rotary_emb(ev, epos)
                ekr = ek * c2.unsqueeze(1) + ml.rotate_half(ek) * s2.unsqueeze(1)
                o = F.scaled_dot_product_attention(qr, torch.cat([kr, ekr], 2), torch.cat([v, ev], 2),
                                                   attn_mask=mask, is_causal=False)
        o = o.transpose(1, 2).reshape(b, S, H * D)
        return self.o_proj(o), None, past_key_value

    def layer_pre(L: int) -> Any:
        def hook(mod: Any, a: tuple, kw: dict) -> Any:
            hs = a[0] if a else kw["hidden_states"]
            if ST["mode"] == "record":
                ST["rec"]["h"][L] = hs[0].clone()
            elif ST["mode"] == "patch" and ST["res"].get(L):
                hs = hs.clone()
                for op in ST["res"][L]:
                    hs[op["row"], op["iA"]] = ST["recs"][op["j"]]["h"][L][op["iB"]]
                if a:
                    return (hs,) + tuple(a[1:]), kw
                kw["hidden_states"] = hs
                return a, kw
            return None
        return hook

    for L, lay in enumerate(layers):
        lay.register_forward_pre_hook(layer_pre(L), with_kwargs=True)
    ml.LlamaSdpaAttention.forward = attn_forward
    EMB: dict[str, Any] = {}
    lm.register_forward_pre_hook(lambda m, a, kw: EMB.__setitem__("e", kw["inputs_embeds"]), with_kwargs=True)

    prefix_ids = tok("In: What action should the robot take to")["input_ids"]

    def build(sent: str, pil: list, state: Any, unnorm: str) -> dict:
        prompt = f"In: What action should the robot take to {sent.lower()}?\nOut:"
        inp = proc(prompt, pil[0]).to("cuda", dtype=torch.bfloat16)
        inp["pixel_values"] = torch.cat(
            [inp["pixel_values"], proc(prompt, pil[1]).to("cuda", dtype=torch.bfloat16)["pixel_values"]], 1)
        prop = normalize_proprio(state.copy(), vla.norm_stats[unnorm]["proprio"])
        ids = inp["input_ids"][0].tolist()
        if ids[-1] != 29871:
            ids = ids + [29871]
        assert ids[: len(prefix_ids)] == prefix_ids, (tok.convert_ids_to_tokens(ids[:12]), prefix_ids)
        q = max(i for i, t in enumerate(ids) if tok.decode([t]).strip() == "?")
        P = len(ids) - 1
        t0 = 514
        act0 = t0 + P
        rg = lambda a_, b_: torch.arange(a_, b_, device="cuda")  # noqa: E731
        R = {"bos": rg(0, 1), "img1": rg(1, 257), "wrist": rg(257, 513), "img": rg(1, 513), "prop": rg(513, 514),
             "text": rg(t0, act0), "pre": rg(t0, t0 + len(prefix_ids) - 1),
             "instr": rg(t0 + len(prefix_ids) - 1, t0 + q - 1), "post": rg(t0 + q - 1, act0),
             "stop": rg(act0 + 56, act0 + 57)}
        R["ctx"] = torch.cat([rg(0, act0), R["stop"]])
        assert tok.decode(ids[q:]).startswith("?"), tok.decode(ids[q:])
        assert sent.lower().startswith(tok.decode(ids[len(prefix_ids):q]).strip()[:5])
        return dict(inp=inp, prop=prop, R=R, act0=act0, S=act0 + 57)

    def record(x: dict, unnorm: str, mass: bool = False) -> Any:
        ST.update(mode="record", rec={"k": [None] * N_LAYERS, "v": [None] * N_LAYERS, "h": [None] * N_LAYERS},
                  act0=x["act0"], mass={} if mass else None,
                  mass_regions={k_: v_ for k_, v_ in x["R"].items() if k_ != "ctx"} | {
                      "act": torch.arange(x["act0"], x["act0"] + 56, device="cuda")})
        with torch.inference_mode():
            _, ahs = vla.predict_action(**x["inp"], unnorm_key=unnorm, do_sample=False, proprio=x["prop"],
                                        proprio_projector=pp, action_head=head, use_film=False)
            a = head.predict_action(ahs).float().reshape(1, 8, 7)
        x["rec"], x["emb"] = ST["rec"], EMB["e"]
        x["mass"] = ST["mass"]
        assert x["emb"].shape[1] == x["S"], (x["emb"].shape, x["S"])
        ST["mode"] = "off"
        return a

    def forward_rows(emb: Any, act0: int, r: int) -> Any:
        with torch.inference_mode():
            hs = lm.model(inputs_embeds=emb.expand(r, -1, -1).contiguous(), attention_mask=None,
                          use_cache=False).last_hidden_state
            return head.predict_action(hs[:, act0:act0 + 56]).float().reshape(r, 8, 7)

    first_check = True
    for g in groups:
        suite, a, prs = g["suite"], g["a"], g["pairs"]
        fo = out / f"{suite}_a{a}.csv"
        if fo.exists():
            log(f"{fo.name} exists, skip")
            continue
        frames = g["frames"][: args.limit_frames] if args.limit_frames else g["frames"]
        sents = [prs[0]["instr_a"]] + [p["instr_b"] for p in prs]
        unnorm = f"{suite}_no_noops"
        n = len(sents)
        log(f"{suite} A={a} ({sents[0]}): {len(prs)} pairs, {len(frames)} frames")
        rows, lrows, checks = [], [], []
        t_start = time.time()
        for fr in frames:
            d = np.load(fr["wire"])
            c = fr["call"]
            imgs = [resize_image_for_policy(np.ascontiguousarray(d[k_][c]), 224) for k_ in ("image", "image2")]
            pil = prepare_images_for_vla(imgs, cfg)
            state = d["state"][c].astype(np.float64)
            X = [build(s, pil, state, unnorm) for s in sents]
            if first_check:  # my attention forward vs the fork's original one
                ST["mode"] = "off"
                with torch.inference_mode():
                    _, ahs = vla.predict_action(**X[0]["inp"], unnorm_key=unnorm, do_sample=False,
                                                proprio=X[0]["prop"], proprio_projector=pp, action_head=head)
                    a_orig = head.predict_action(ahs).float().reshape(1, 8, 7)
            acts = [record(X[i], unnorm, mass=(i == 0)) for i in range(n)]
            aA = acts[0]
            if first_check:
                log(f"check: hooked vs original forward max|da| = {float((aA - a_orig).abs().max()):.2e}, "
                    f"|aA|max {float(aA.abs().max()):.2f}")
                first_check = False
            ST["recs"] = [x["rec"] for x in X]
            ST["delta"] = [X[0]["act0"] - x["act0"] for x in X]
            RA = X[0]["R"]
            actq = torch.arange(X[0]["act0"], X[0]["act0"] + 56, device="cuda")
            allq = torch.arange(X[0]["S"], device="cuda")
            manual_vs_pred = float((forward_rows(X[0]["emb"], X[0]["act0"], 1) - aA).abs().max())

            def proj(x: Any, j: int) -> float:
                dB = (acts[j] - aA).flatten()
                return float(((x - aA).flatten() * dB).sum() / dB.pow(2).sum())

            # per-layer diagnostics: how far B's K/V/h at A's (equal-length) regions differ from A's
            for L in range(N_LAYERS):
                for rg in ("img", "prop", "post", "bos"):
                    for j in range(1, n):
                        iA, iB = RA[rg], X[j]["R"][rg]
                        kA, vA, hA = (X[0]["rec"][t][L] for t in ("k", "v", "h"))
                        kB, vB, hB = (X[j]["rec"][t][L] for t in ("k", "v", "h"))
                        rel = lambda u, w: float((u - w).float().norm() / w.float().norm())  # noqa: E731
                        lrows.append(dict(pair=prs[j - 1]["id"], suite=suite, a=a, init=fr["init"], call=c,
                                          phase=fr["phase"], layer=L, region=rg,
                                          dk=rel(kB[:, iB], kA[:, iA]), dv=rel(vB[:, iB], vA[:, iA]),
                                          dh=rel(hB[iB], hA[iA]),
                                          mass=X[0]["mass"][L][rg] if rg in X[0]["mass"][L] else None))
                for rg in ("text", "instr", "pre", "act", "stop"):
                    lrows.append(dict(pair="", suite=suite, a=a, init=fr["init"], call=c, phase=fr["phase"],
                                      layer=L, region=rg, dk=None, dv=None, dh=None, mass=X[0]["mass"][L][rg]))

            specs = [(ci, j) for j in range(1, n) for ci in range(len(CONDS))]
            res = np.zeros(len(specs))
            for s0 in range(0, len(specs), args.chunk):
                ch = specs[s0:s0 + args.chunk]
                ops: dict[int, list] = {}
                rops: dict[int, list] = {}
                for r, (ci, j) in enumerate(ch):
                    _, kind, rg, lays, ps = CONDS[ci]
                    iA, iB = RA[rg], X[j]["R"][rg]
                    if kind == "res":
                        assert len(iA) == len(iB)
                        for L in lays:
                            rops.setdefault(L, []).append(dict(row=r, iA=iA, iB=iB, j=j))
                        continue
                    part, scope = ps.split(":")
                    if part != "kv":
                        assert len(iA) == len(iB)
                    for L in lays:
                        ops.setdefault(L, []).append(dict(row=r, iA=iA, iB=iB, j=j, part=part,
                                                          qs=actq if scope == "act" else allq))
                ST.update(mode="patch", ops=ops, res=rops)
                xs = forward_rows(X[0]["emb"], X[0]["act0"], len(ch))
                ST["mode"] = "off"
                for r, (ci, j) in enumerate(ch):
                    res[s0 + r] = proj(xs[r], j)
            for q_, (ci, j) in enumerate(specs):
                rows.append(dict(pair=prs[j - 1]["id"], suite=suite, a=a, init=fr["init"], call=c, t=fr["t"],
                                 phase=fr["phase"], dist=float((acts[j] - aA).norm()), cond=CONDS[ci][0],
                                 proj=res[q_]))
            pick = lambda nm: float(np.mean([res[q_] for q_, (ci, j) in enumerate(specs)  # noqa: E731
                                             if CONDS[ci][0] == nm]))
            checks.append(dict(init=fr["init"], call=c, manual_vs_pred=manual_vs_pred, none=pick("none"),
                               all_from_B=pick("kv_ctx_all@act"),
                               dist=float(np.mean([float((acts[j] - aA).norm()) for j in range(1, n)]))))
            del X, ST["recs"]
            torch.cuda.empty_cache()
        with gzip.open(out / f"{suite}_a{a}_layers.csv.gz", "wt", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(lrows[0]))
            w.writeheader()
            w.writerows(lrows)
        (out / f"{suite}_a{a}_checks.json").write_text(json.dumps(checks))
        with open(fo, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        ck = {k_: float(np.mean([c_[k_] for c_ in checks])) for k_ in checks[0]}
        log(f"  done {len(frames)} frames in {time.time() - t_start:.0f}s; checks {ck}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--gpu", type=int, default=6)
    ap.add_argument("--pair-ids", default="")
    ap.add_argument("--out-name", default="screen")
    ap.add_argument("--limit-a", type=int, default=0)
    ap.add_argument("--limit-frames", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=16)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
