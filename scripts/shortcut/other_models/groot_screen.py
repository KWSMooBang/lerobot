"""T097: open-loop patching screen for GR00T N1.7 LIBERO (official nvidia/GR00T-N1.7-LIBERO per-suite weights).

Same pairs, frames, noise keys and metric as the π0.5 / MolmoAct2 screens (proj on the normalized 16x7 chunk;
rows differ only in the instruction).

GR00T N1.7 layout: Qwen3-VL (Cosmos-Reason2-2B) truncated at layer 16 reads
"<|im_start|>user\\n <vision> img1 (64) </vision> <vision> img2 (64) </vision> <instr> <|im_end|>\\n";
the layer-16 output (`feat`) goes through a LayerNorm and a 4-layer self-attention transformer without positions
or mask (`vl` = vl_embeds). The 32-block action DiT alternates self-attention (odd blocks) and cross-attention to
vl (even blocks): blocks 0, 4, 8, ... attend to the non-image tokens, blocks 2, 6, 10, ... to the image tokens.
Neither the vl self-attention nor the DiT cross-attention has positions on the context side, so a patched
context is A's tokens outside a region plus B's tokens inside it (lengths may differ).
Images precede the text in the causal LLM, so `feat` image tokens are identical for A and B; the vl
self-attention can move instruction information into them.

Conditions:
  vl_<region>_<blocks>@all      vl (post self-attention) tokens of a region from B at the given cross blocks
  vl_<region>_all@<steps>       ... at all cross blocks for a subset of the 4 denoising steps
  vl_all_b<k>@all               all of B's vl at a single cross block k
  feat_<region>_all@all         layer-16 features of a region from B (then the vl self-attention runs on the mix)
Regions: all, img (image pad tokens), text (all non-image tokens), instr (instruction words), tail
(<|im_end|>\\n), wrap (tokens before/between the images). Flow: t = 0 (noise) -> 1, 4 Euler steps.

Usage: python groot_screen.py --root <phase dir with pairs.csv, baseline> --out-name screen --gpu 1
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE.parent), str(HERE.parent / "circuit"), str(HERE.parent / "sae")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ.setdefault("SC_GROOT_PROC", "/cache/huggingface/hub/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/"
                      "89644892e4d85e24eaac8bacfd4f463576704203")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

SNAP = "/cache/huggingface/hub/models--nvidia--GR00T-N1.7-LIBERO/snapshots/658540327860f93dd2cb9c1ed3e3b10fb792a0eb"
N_BLOCKS = 32
CROSS = list(range(0, N_BLOCKS, 2))
TEXT_B = [b for b in CROSS if b % 4 == 0]
IMG_B = [b for b in CROSS if b % 4 == 2]
BLOCK_SETS = {"all": CROSS, "textblk": TEXT_B, "imgblk": IMG_B, "B0-7": [b for b in CROSS if b < 8],
              "B8-15": [b for b in CROSS if 8 <= b < 16], "B16-23": [b for b in CROSS if 16 <= b < 24],
              "B24-31": [b for b in CROSS if b >= 24]}
REGIONS = ("all", "img", "text", "instr", "tail", "wrap")


def conditions(n_steps: int) -> list[tuple[str, str, str, tuple, tuple]]:
    """(name, stage, region, blocks, steps)."""
    S = tuple(range(n_steps))
    out = []
    for rg in REGIONS:
        for b, bl in BLOCK_SETS.items():
            out.append((f"vl_{rg}_{b}@all", "vl", rg, tuple(bl), S))
    step_sets = {f"s{i}": (i,) for i in range(n_steps)}
    step_sets.update({"s0-1": (0, 1), f"s2-{n_steps - 1}": tuple(range(2, n_steps))})
    for rg in ("all", "img", "text"):
        for s, st in step_sets.items():
            out.append((f"vl_{rg}_all@{s}", "vl", rg, tuple(CROSS), st))
    for b in CROSS:
        out.append((f"vl_all_b{b}@all", "vl", "all", (b,), S))
    for rg in ("all", "img", "text", "instr", "tail"):
        out.append((f"feat_{rg}_all@all", "feat", rg, tuple(CROSS), S))
    return out


def run(args: argparse.Namespace) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import lerobot_eval_libero  # noqa: F401  (LIBERO config, GR00T processor / decode patches)
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F  # noqa: N812
    from collect import noise_for
    from phase26_screen import frames_for

    from lerobot.envs.configs import LiberoEnv
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.policies.groot.configuration_groot import GrootConfig

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    root = Path(args.root)
    out = root / args.out_name
    out.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_csv(root / "pairs.csv")
    pairs = pairs[(pairs.set != "self") & pairs.suite.isin(args.suites.split(","))]
    if args.pair_ids:
        pairs = pairs[pairs.id.isin(args.pair_ids.split(","))]
    groups = list(pairs.groupby(["suite", "a"]))[args.shard :: args.nshard]
    if args.limit_a:
        groups = groups[: args.limit_a]
    loaded: dict[str, Any] = {}

    def load(suite: str) -> Any:
        if loaded.get("suite") != suite:
            loaded.clear()
            torch.cuda.empty_cache()
            cfg = GrootConfig(base_model_path=f"{SNAP}/{suite}", embodiment_tag="libero_sim",
                              use_relative_actions=False, device="cuda")
            env = LiberoEnv(task=suite, camera_name_mapping={"agentview_image": "image",
                                                             "robot0_eye_in_hand_image": "wrist_image"})
            pol = make_policy(cfg, env_cfg=env).eval()
            pre, _ = make_pre_post_processors(policy_cfg=pol.config, pretrained_path=None,
                                              preprocessor_overrides={"device_processor": {"device": "cuda"}})
            loaded.update(suite=suite, pol=pol, pre=pre)
        return loaded["pol"], loaded["pre"]

    from transformers import AutoTokenizer

    tk = AutoTokenizer.from_pretrained(os.environ["SC_GROOT_PROC"])
    VS, VE, IME = (tk.convert_tokens_to_ids(t) for t in ("<|vision_start|>", "<|vision_end|>", "<|im_end|>"))

    for (suite, a), grp in groups:
        fo = out / f"{suite}_a{a}.csv"
        if fo.exists():
            log(f"{fo.name} exists, skip")
            continue
        pol, pre = load(suite)
        gm = pol._groot_model
        ah = gm.action_head
        dit = ah.model
        assert len(dit.transformer_blocks) == N_BLOCKS and dit.attend_text_every_n_blocks == 2
        NST = ah.num_inference_timesteps
        CONDS = conditions(NST)
        frames = frames_for(root, suite, a, args.inits, args.calls_pre, args.calls_post)
        if args.limit_frames:
            frames = frames[: args.limit_frames]
        prs = grp.to_dict("records")
        sents = [prs[0]["instr_a"]] + [p["instr_b"] for p in prs]
        log(f"{suite} A={a} ({sents[0]}): {len(prs)} pairs, {len(frames)} frames, {len(CONDS)} conditions, "
            f"{NST} steps")
        rows, crow, checks = [], [], []
        t0 = time.time()
        for fr in frames:
            d = np.load(fr["wire"])
            c = fr["call"]
            img = torch.from_numpy(d["image"][c]).permute(2, 0, 1).float().div(255)[None]
            img2 = torch.from_numpy(d["image2"][c]).permute(2, 0, 1).float().div(255)[None]
            st = torch.from_numpy(d["state"][c]).float()[None]
            noise1 = noise_for(np.array([fr["ep_key"]]), np.array([c]),
                               (ah.config.action_horizon, ah.action_dim), 0).cuda()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=pol.config.use_bf16):
                feats, vls, imask, regs, refs = [], [], [], [], []
                for s in sents:
                    ob = pre({"observation.images.image": img, "observation.images.wrist_image": img2,
                              "observation.state": st, "task": [s]})
                    gi = pol._filter_groot_inputs(ob, include_action=False)
                    bin_, ain = gm.prepare_input(gi)
                    bo = gm.backbone(bin_)
                    assert bool(bo.backbone_attention_mask.all())
                    f = bo.backbone_features
                    feats.append(f[0])
                    vls.append(ah.vl_self_attention(ah.vlln(f))[0])
                    imask.append(bo.image_mask[0])
                    ids = bin_["input_ids"][0].tolist()
                    last_ve = max(i for i, x in enumerate(ids) if x == VE)
                    ime = ids.index(IME, last_ve)
                    T = len(ids)
                    im = bo.image_mask[0]
                    rg = {"all": list(range(T)), "img": torch.nonzero(im).flatten().tolist(),
                          "text": torch.nonzero(~im).flatten().tolist(), "instr": list(range(last_ve + 1, ime)),
                          "tail": list(range(ime, T)),
                          "wrap": [i for i in range(last_ve + 1) if not bool(im[i])]}
                    regs.append({k: torch.tensor(v, device="cuda") for k, v in rg.items()})
                    if not refs:
                        state_feat = ah.state_encoder(ain.state.view(1, 1, -1), ain.embodiment_id)
                        emb = ain.embodiment_id
                        ref = gm.action_head.get_action(bo, ain, noise=noise1.clone())["action_pred"]
                        refs.append(ref)
                H = pol._resolve_prediction_horizon(refs[0])
                feat_img_diff = max(float((feats[0][regs[0]["img"]] - feats[j][regs[j]["img"]]).abs().max())
                                    for j in range(1, len(sents)))

                def denoise(ctxs: list, noise: Any, commit: bool = False) -> tuple[Any, list]:
                    """ctxs[step][block] = (enc (r,S,D), image_mask (r,S), valid (r,S))."""
                    r = noise.shape[0]
                    x_t = noise.to(torch.float32).clone()
                    sf, em = state_feat.expand(r, -1, -1), emb.expand(r)
                    est = []
                    for k in range(NST):
                        t_disc = int(k / float(NST) * ah.num_timestep_buckets)
                        tt = torch.full((r,), t_disc, device="cuda")
                        af = ah.action_encoder(x_t.to(state_feat.dtype), tt, em)
                        if ah.config.add_pos_embed:
                            pos = torch.arange(af.shape[1], device="cuda")
                            af = af + ah.position_embedding(pos).unsqueeze(0)
                        h = torch.cat((sf, af), dim=1).contiguous()
                        temb = dit.timestep_encoder(tt)
                        for b, block in enumerate(dit.transformer_blocks):
                            if b % 2 == 1:
                                h = block(h, attention_mask=None, encoder_hidden_states=None,
                                          encoder_attention_mask=None, temb=temb)
                            else:
                                enc, im_, va = ctxs[k][b]
                                m = (~im_ & va) if b % (2 * dit.attend_text_every_n_blocks) == 0 else (im_ & va)
                                h = block(h, attention_mask=None, encoder_hidden_states=enc,
                                          encoder_attention_mask=m, temb=temb)
                        shift, scale = dit.proj_out_1(F.silu(temb)).chunk(2, dim=1)
                        h = dit.norm_out(h) * (1 + scale[:, None]) + shift[:, None]
                        v = ah.action_decoder(dit.proj_out_2(h), em)[:, -ah.action_horizon:].float()
                        if commit:
                            est.append((x_t + (1 - k / NST) * v)[:, :H, :7])
                        x_t = x_t + v / NST
                    return x_t[:, :H, :7], est

                def ctx_of(enc: Any, im_: Any) -> list:
                    va = torch.ones_like(im_)
                    blk = {b: (enc, im_, va) for b in CROSS}
                    return [blk] * NST

                aA, _ = denoise(ctx_of(vls[0][None], imask[0][None]), noise1)
                manual_vs_sampler = float((refs[0][:, :H, :7].float() - aA).abs().max())
                aB = [denoise(ctx_of(vls[j][None], imask[j][None]), noise1)[0] for j in range(1, len(sents))]

                def proj(x: Any, j: int) -> Any:
                    dB = (aB[j - 1] - aA).flatten(1)
                    return ((x - aA).flatten(1) * dB).sum(1) / dB.pow(2).sum(1)

                # feat-stage mixes: run the vl self-attention on A-outside-region + B-region tokens
                feat_vl: dict[tuple[int, str], tuple[Any, Any]] = {}
                for j in range(1, len(sents)):
                    for rg in {cd[2] for cd in CONDS if cd[1] == "feat"}:
                        keep = torch.ones(feats[0].shape[0], dtype=torch.bool, device="cuda")
                        keep[regs[0][rg]] = False
                        mix = torch.cat([feats[0][keep], feats[j][regs[j][rg]]])[None]
                        mim = torch.cat([imask[0][keep], imask[j][regs[j][rg]]])[None]
                        feat_vl[(j, rg)] = (ah.vl_self_attention(ah.vlln(mix)), mim)

                specs = [(ci, j) for j in range(1, len(sents)) for ci in range(len(CONDS))]
                res = np.zeros(len(specs))
                for s0 in range(0, len(specs), args.chunk):
                    ch = specs[s0:s0 + args.chunk]
                    r = len(ch)
                    TA = vls[0].shape[0]
                    ext = []
                    for ci, j in ch:
                        _, stage, rg, _, _ = CONDS[ci]
                        ext.append(feat_vl[(j, rg)][0].shape[1] if stage == "feat" else TA + len(regs[j][rg]))
                    S = max(ext)
                    D = vls[0].shape[1]
                    encP = torch.zeros(r, S, D, device="cuda", dtype=vls[0].dtype)
                    imP = torch.zeros(r, S, dtype=torch.bool, device="cuda")
                    vaP = torch.zeros_like(imP)
                    encA = torch.zeros_like(encP)
                    imA, vaA = torch.zeros_like(imP), torch.zeros_like(imP)
                    encA[:, :TA], imA[:, :TA], vaA[:, :TA] = vls[0], imask[0], True
                    for q, (ci, j) in enumerate(ch):
                        _, stage, rg, _, _ = CONDS[ci]
                        if stage == "feat":
                            e, mi = feat_vl[(j, rg)]
                            n_ = e.shape[1]
                            encP[q, :n_], imP[q, :n_], vaP[q, :n_] = e[0], mi[0], True
                        else:
                            iB = regs[j][rg]
                            encP[q, :TA], imP[q, :TA], vaP[q, :TA] = vls[0], imask[0], True
                            vaP[q, regs[0][rg]] = False
                            encP[q, TA:TA + len(iB)] = vls[j][iB]
                            imP[q, TA:TA + len(iB)] = imask[j][iB]
                            vaP[q, TA:TA + len(iB)] = True
                    ctxs = []
                    for k in range(NST):
                        blk = {}
                        for b in CROSS:
                            use = torch.tensor([b in CONDS[ci][3] and k in CONDS[ci][4] for ci, _ in ch],
                                               device="cuda")
                            u3 = use[:, None, None]
                            u2 = use[:, None]
                            blk[b] = (torch.where(u3, encP, encA), torch.where(u2, imP, imA),
                                      torch.where(u2, vaP, vaA))
                        ctxs.append(blk)
                    xs, _ = denoise(ctxs, noise1.expand(r, -1, -1))
                    for q, (ci, j) in enumerate(ch):
                        res[s0 + q] = float(proj(xs[q:q + 1], j)[0])
                for j in range(1, len(sents)):
                    _, est = denoise(ctx_of(vls[j][None], imask[j][None]), noise1, commit=True)
                    for k, e in enumerate(est):
                        crow.append(dict(pair=prs[j - 1]["id"], suite=suite, a=a, init=fr["init"], call=c,
                                         t=fr["t"], phase=fr["phase"], step=k, cond="all",
                                         commit=float(proj(e, j)[0])))
            for q, (ci, j) in enumerate(specs):
                rows.append(dict(pair=prs[j - 1]["id"], suite=suite, a=a, init=fr["init"], call=c, t=fr["t"],
                                 phase=fr["phase"], dist=float((aB[j - 1] - aA).norm()), cond=CONDS[ci][0],
                                 proj=res[q]))
            allB = [res[q] for q, (ci, j) in enumerate(specs) if CONDS[ci][0] == "vl_all_all@all"]
            fallB = [res[q] for q, (ci, j) in enumerate(specs) if CONDS[ci][0] == "feat_all_all@all"]
            checks.append(dict(init=fr["init"], call=c, manual_vs_sampler=manual_vs_sampler,
                               feat_img_diff=feat_img_diff, all_from_B=float(np.mean(allB)),
                               feat_all_from_B=float(np.mean(fallB))))
        pd.DataFrame(crow).to_csv(out / f"{suite}_a{a}_commit.csv", index=False)
        (out / f"{suite}_a{a}_checks.json").write_text(json.dumps(checks))
        pd.DataFrame(rows).to_csv(fo, index=False)
        log(f"  done {len(frames)} frames in {time.time() - t0:.0f}s; checks {pd.DataFrame(checks).mean().to_dict()}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--suites", default="libero_goal,libero_object")
    ap.add_argument("--inits", type=int, default=5)
    ap.add_argument("--calls-pre", type=int, default=2)
    ap.add_argument("--calls-post", type=int, default=2)
    ap.add_argument("--pair-ids", default="")
    ap.add_argument("--out-name", default="screen")
    ap.add_argument("--limit-a", type=int, default=0)
    ap.add_argument("--limit-frames", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=64)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
