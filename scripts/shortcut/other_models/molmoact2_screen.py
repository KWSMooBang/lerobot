"""T096: open-loop KV patching screen for MolmoAct2-LIBERO (official allenai/MolmoAct2-LIBERO weights).

Same pairs, frames, noise keys and metric as the π0.5 screens (phase30 / phase34): each frame is a policy-call
observation of a π0.5 rollout of instruction A; rows differ only in the instruction (A, or B of a pair). The
metric is proj = <a_X - a_A, a_B - a_A> / |a_B - a_A|^2 on the normalized 10x7 action chunk.

MolmoAct2 layout: a causal Qwen3 LLM (36 layers, 8 KV heads) reads [Image 1 (198 tokens), Image 2 (198), user
text]; the user text is "The task is to <instr>. The setup is ... The current state of the robot is <state>.
The expected control mode is ... Given these, what action should the robot take to complete the task?" plus the
assistant header. Images come before the text, so with causal attention their KV cannot carry the instruction.
The action expert (36 blocks, one per LLM layer) cross-attends to the projected per-layer K/V of all prompt
tokens. That cross-attention has no positional encoding on the context side, so a patched context is built by
taking A's tokens outside a region and B's tokens inside it, even when the region lengths differ (the context
is A's 489 slots + B's region tokens, with per-layer key masks).

Regions: all, img, text (user turn), task ("The task is to <instr>."), instr (instruction words), post (from
"The setup" to the end), state (state tokens), tail ("Given these ..." to the end).
Conditions: region x layer band (all steps); region x denoising-step set (all layers); single-layer and
cumulative layer sweeps for text/post; k-only / v-only for equal-length regions (img, post).
Flow: MolmoAct2 integrates t = 0 (noise) -> 1 (data), traj += v/N, so denoising step 0 is the noisiest.

Usage: python molmoact2_screen.py --root <phase dir with pairs.csv, baseline> --out-name screen --gpu 6
       [--pair-ids ...] [--shard k --nshard n]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
for p in (str(HERE.parent), str(HERE.parent / "circuit"), str(HERE.parent / "sae")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

N_LAYERS = 36
N_STEPS = 10
BANDS = {"all": range(36), "L0-8": range(0, 9), "L9-17": range(9, 18), "L18-26": range(18, 27),
         "L27-35": range(27, 36)}
STEP_SETS = {"all": range(10), "s0-4": range(0, 5), "s5-9": range(5, 10), "s0-6": range(0, 7),
             "s7-9": range(7, 10), "s8-9": range(8, 10), "s9": range(9, 10), "s0": range(0, 1)}
REGIONS = ("all", "img", "text", "task", "instr", "post", "state", "tail")


def conditions() -> list[tuple[str, str, tuple, str, tuple]]:
    """(name, region, layers, part, steps)."""
    out = []
    for rg in REGIONS:
        for b, lays in BANDS.items():
            out.append((f"kv_{rg}_{b}@all", rg, tuple(lays), "kv", tuple(range(10))))
    for rg in ("all", "text", "task", "instr", "post", "tail"):
        for s, st in STEP_SETS.items():
            if s != "all":
                out.append((f"kv_{rg}_all@{s}", rg, tuple(range(36)), "kv", tuple(st)))
    for rg in ("text", "post"):
        for L in range(N_LAYERS):
            out.append((f"kv_{rg}_L{L}@all", rg, (L,), "kv", tuple(range(10))))
        for L in range(0, 36, 4):
            out.append((f"kv_{rg}_ge{L}@all", rg, tuple(range(L, 36)), "kv", tuple(range(10))))
            out.append((f"kv_{rg}_le{L + 3}@all", rg, tuple(range(0, L + 4)), "kv", tuple(range(10))))
    for rg in ("img", "post"):
        for part in ("k", "v"):
            out.append((f"{part}_{rg}_all@all", rg, tuple(range(36)), part, tuple(range(10))))
    return out


def run(args: argparse.Namespace) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import common

    common.ensure_libero_config()
    import numpy as np
    import pandas as pd
    import torch
    from collect import noise_for
    from phase26_screen import frames_for

    from lerobot.envs.configs import LiberoEnv
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.policies.molmoact2.configuration_molmoact2 import MolmoAct2Config
    from lerobot.policies.molmoact2.molmoact2_hf_model import modeling_molmoact2 as hf

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    root = Path(args.root)
    out = root / args.out_name
    out.mkdir(parents=True, exist_ok=True)
    cfg = MolmoAct2Config(checkpoint_path="allenai/MolmoAct2-LIBERO", norm_tag="libero",
                          inference_action_mode="continuous", dtype=torch.float32, train_mode_vlm="freeze",
                          device="cuda", enable_inference_cuda_graph=False)
    env = LiberoEnv(task="libero_goal", camera_name_mapping={"agentview_image": "image",
                                                            "robot0_eye_in_hand_image": "wrist_image"})
    pol = make_policy(cfg, env_cfg=env).eval()
    pre, _ = make_pre_post_processors(policy_cfg=pol.config, pretrained_path=None,
                                      preprocessor_overrides={"device_processor": {"device": "cuda"}})
    bb = pol._backbone()
    ae = bb._require_action_expert()
    assert len(ae.blocks) == N_LAYERS
    from transformers import AutoTokenizer

    ID: dict[str, int] = {}

    def tid(s: str) -> int:
        if s not in ID:
            ID[s] = int(pol_tokenizer.convert_tokens_to_ids(s))
        return ID[s]

    pol_tokenizer = None
    for st in pre.steps:  # the MolmoAct2 processor step holds the HF processor / tokenizer
        for attr in ("processor", "_processor", "hf_processor"):
            proc = getattr(st, attr, None)
            if proc is not None and hasattr(proc, "tokenizer"):
                pol_tokenizer = proc.tokenizer
    if pol_tokenizer is None:
        from huggingface_hub import snapshot_download

        pol_tokenizer = AutoTokenizer.from_pretrained(snapshot_download("allenai/MolmoAct2-LIBERO"),
                                                      trust_remote_code=True)

    # ---- cross-attention recorder (attention mass per region, |sum_j w_j (v_B - v_A)_j|) ----
    REC: dict[str, Any] = {"on": False}
    _attn = hf.ActionExpertCrossAttention._attention

    def _attention(self: Any, q: Any, k: Any, v: Any, *, attn_mask: Any = None) -> Any:
        if REC["on"]:
            qh, kh = q.transpose(1, 2).float(), k.transpose(1, 2).float()  # B,H,T,d / B,H,S,d
            s = qh @ kh.transpose(-1, -2) / qh.shape[-1] ** 0.5
            if attn_mask is not None:
                s = s + attn_mask.float()
            w = s.softmax(-1)  # B,H,T,S
            L, k_ = REC["L"], REC["step"]
            for rg, idx in REC["regions"].items():
                mass = w[..., idx].sum(-1).mean().item()
                dv = REC["dv"].get((L, rg))
                dvc = float("nan")
                if dv is not None:  # dv: B,S_r,H,d aligned with idx
                    o = torch.einsum("bhts,bshd->bhtd", w[..., idx], dv.float())
                    dvc = o.norm(dim=-1).mean().item()
                REC["rows"].append((k_, L, rg, mass, dvc))
        return _attn(self, q, k, v, attn_mask=attn_mask)

    hf.ActionExpertCrossAttention._attention = _attention

    nshape = (int(bb.config.max_action_horizon), int(bb.config.max_action_dim))
    mask_on = bool(bb.config.mask_action_dim_padding)

    def mask_dims(x: Any, adp: Any) -> Any:
        return bb._mask_action_dim_tensor(x, action_dim_is_pad=adp, enabled=mask_on)

    def flow(ctxs: list, pick: list, noise: Any, adp: Any, commit: bool = False) -> tuple[Any, list]:
        """ctxs: list of (kv_list [(k,v)]*36, masks [36 x (r,1,1,S) additive]); pick[step] -> ctx index."""
        r = noise.shape[0]
        ts = [torch.full((r,), i / N_STEPS, device="cuda", dtype=torch.float32) for i in range(N_STEPS)]
        mods = ae.get_or_prepare_modulation_cache(ts, cache_key=(N_STEPS, r, "cuda", torch.float32))
        rope = ae.blocks[0].self_attn.rope.build_cache(seq_len=noise.shape[1], device=noise.device,
                                                        dtype=torch.float32)
        x_t = mask_dims(noise, adp)
        est = []
        for i in range(N_STEPS):
            kvs, masks = ctxs[pick[i]]
            m = mods[i]
            REC["step"] = i
            x = ae.action_embed(x_t)
            for L, block in enumerate(ae.blocks):
                REC["L"] = L
                x = block(x, m.conditioning, cross_kv=kvs[L], self_attn_mask=None, attn_mask=masks[L],
                          is_causal=ae.config.causal_attn, modulation=m.block_modulations[L], rope_cache=rope)
            vel = mask_dims(ae.final_layer(x, m.conditioning, modulation=m.final_modulation), adp)
            if commit:
                est.append((x_t + (1 - i / N_STEPS) * vel)[:, :, :7].float())
            x_t = mask_dims(x_t + vel / N_STEPS, adp)
        return x_t[:, :, :7].float(), est

    def additive(m: Any) -> Any:  # bool (r,S) -> (r,1,1,S) additive float
        return (~m)[:, None, None, :].float() * torch.finfo(torch.float32).min

    def regions_of(ids: Any, tt: Any, enc: Any) -> dict:
        ids_l = ids.tolist()
        n = len(ids_l)
        img = torch.nonzero(tt).flatten()
        last_img = int(img[-1])
        u = next(i for i in range(last_img + 1, n) if ids_l[i] == tid("<|im_start|>"))
        s_setup = ids_l.index(tid("<setup_start>"))
        post0 = s_setup - 4
        assert pol_tokenizer.decode([ids_l[post0]]) == " The", pol_tokenizer.decode(ids_l[post0:s_setup + 1])
        assert pol_tokenizer.decode(ids_l[u + 3:u + 7]) == "The task is to", pol_tokenizer.decode(ids_l[u:u + 8])
        st0, st1 = ids_l.index(tid("<state_start>")), ids_l.index(tid("<state_end>"))
        valid = torch.nonzero(enc).flatten().tolist()
        last = valid[-1]
        tail0 = next(i for i in range(st1, n) if pol_tokenizer.decode([ids_l[i]]) == " Given")
        rng = lambda a, b: torch.tensor([i for i in range(a, b + 1) if enc[i]], device="cuda")  # noqa: E731
        return {"all": torch.tensor(valid, device="cuda"), "img": img.cuda(), "text": rng(u, last),
                "task": rng(u + 3, post0 - 1), "instr": rng(u + 7, post0 - 2), "post": rng(post0, last),
                "state": rng(st0, st1), "tail": rng(tail0, last)}

    pairs = pd.read_csv(root / "pairs.csv")
    pairs = pairs[(pairs.set != "self") & pairs.suite.isin(args.suites.split(","))]
    if args.pair_ids:
        pairs = pairs[pairs.id.isin(args.pair_ids.split(","))]
    groups = list(pairs.groupby(["suite", "a"]))[args.shard :: args.nshard]
    if args.limit_a:
        groups = groups[: args.limit_a]
    CONDS = conditions()
    log(f"{len(groups)} groups, {len(CONDS)} conditions")

    for (suite, a), grp in groups:
        fo = out / f"{suite}_a{a}.csv"
        if fo.exists():
            log(f"{fo.name} exists, skip")
            continue
        frames = frames_for(root, suite, a, args.inits, args.calls_pre, args.calls_post)
        if args.limit_frames:
            frames = frames[: args.limit_frames]
        prs = grp.to_dict("records")
        sents = [prs[0]["instr_a"]] + [p["instr_b"] for p in prs]
        log(f"{suite} A={a} ({sents[0]}): {len(prs)} pairs, {len(frames)} frames")
        rows, crow, arow, checks = [], [], [], []
        t0 = time.time()
        for fr in frames:
            d = np.load(fr["wire"])
            c = fr["call"]
            n = len(sents)
            img = torch.from_numpy(d["image"][c]).permute(2, 0, 1).float().div(255)[None].repeat(n, 1, 1, 1)
            img2 = torch.from_numpy(d["image2"][c]).permute(2, 0, 1).float().div(255)[None].repeat(n, 1, 1, 1)
            st = torch.from_numpy(d["state"][c]).float()[None].repeat(n, 1)
            noise1 = noise_for(np.array([fr["ep_key"]]), np.array([c]), nshape, 0).cuda()
            with torch.inference_mode(), pol._autocast_context():
                ob = pre({"observation.images.image": img, "observation.images.wrist_image": img2,
                          "observation.state": st, "task": list(sents)})
                mi = pol._model_inputs(ob)
                adp = ob["action_dim_is_pad"][:1]
                outs = bb(**mi, use_cache=True)
                raw = bb._extract_kv_states(outs.past_key_values)
                enc = bb._get_encoder_attention_mask(mi["input_ids"], mi.get("attention_mask"))
                kv = ae._prepare_kv_context(raw)  # 36 x (k (n,S,H,d), v)
                R = [regions_of(mi["input_ids"][i], ob["token_type_ids"][i], enc[i]) for i in range(n)]
                img_diff = max(float((raw[L][0][0, R[0]["img"]] - raw[L][0][i, R[i]["img"]]).abs().max())
                               for L in range(N_LAYERS) for i in range(1, n))
                S0 = enc.shape[1]

                def ctx_A(r: int) -> tuple:
                    kvs = [(k[:1].expand(r, -1, -1, -1), v[:1].expand(r, -1, -1, -1)) for k, v in kv]
                    m = additive(enc[:1].expand(r, -1))
                    return kvs, [m] * N_LAYERS

                def ctx_full(i: int) -> tuple:
                    return [(k[i:i + 1], v[i:i + 1]) for k, v in kv], [additive(enc[i:i + 1])] * N_LAYERS

                # baselines: A and each B through the manual loop; check against the policy's own sampler
                aA, _ = flow([ctx_full(0)], [0] * N_STEPS, noise1, adp)
                aB = [flow([ctx_full(i)], [0] * N_STEPS, noise1, adp)[0] for i in range(1, n)]
                ob1 = pre({"observation.images.image": img[:1], "observation.images.wrist_image": img2[:1],
                           "observation.state": st[:1], "task": sents[:1]})
                ref = bb.generate_actions_from_inputs(**pol._model_inputs(ob1), action_dim_is_pad=adp,
                                                      action_horizon=nshape[0], num_steps=N_STEPS,
                                                      noise=noise1.clone())[:, :, :7].float()
                manual_vs_sampler = float((ref - aA).abs().max())

                def proj(x: Any, j: int) -> Any:
                    dB = (aB[j - 1] - aA).flatten(1)
                    return ((x - aA).flatten(1) * dB).sum(1) / dB.pow(2).sum(1)

                specs = [(ci, j) for j in range(1, n) for ci in range(len(CONDS))]
                res = np.zeros(len(specs))
                for s0 in range(0, len(specs), args.chunk):
                    ch = specs[s0:s0 + args.chunk]
                    r = len(ch)
                    Rmax = max(len(R[j][CONDS[ci][1]]) for ci, j in ch)
                    S = S0 + Rmax
                    kvs, masks = [], []
                    baseA = torch.zeros(r, S, dtype=torch.bool, device="cuda")
                    baseA[:, :S0] = enc[0]
                    mpatch = baseA.clone()
                    for q, (ci, j) in enumerate(ch):
                        _, rg, _, part, _ = CONDS[ci]
                        if part == "kv":
                            mpatch[q, R[0][rg]] = False
                            mpatch[q, S0:S0 + len(R[j][rg])] = True
                    addA, addP = additive(baseA), additive(mpatch)
                    for L, (k, v) in enumerate(kv):
                        kk = torch.zeros(r, S, *k.shape[2:], device="cuda", dtype=k.dtype)
                        vv = torch.zeros_like(kk)
                        kk[:, :S0], vv[:, :S0] = k[0], v[0]
                        mL = addA.clone()
                        for q, (ci, j) in enumerate(ch):
                            _, rg, lays, part, _ = CONDS[ci]
                            if L not in lays:
                                continue
                            iA, iB = R[0][rg], R[j][rg]
                            if part == "kv":
                                kk[q, S0:S0 + len(iB)], vv[q, S0:S0 + len(iB)] = k[j, iB], v[j, iB]
                                mL[q] = addP[q]
                            else:
                                assert len(iA) == len(iB), (rg, len(iA), len(iB))
                                if part == "k":
                                    kk[q, iA] = k[j, iB]
                                else:
                                    vv[q, iA] = v[j, iB]
                        kvs.append((kk, vv))
                        masks.append(mL)
                    cP = (kvs, masks)
                    cA = ctx_A(r)
                    # per-row step sets: rows sharing a step set run together
                    stepsets = sorted({CONDS[ci][4] for ci, _ in ch})
                    xs = torch.zeros(r, *aA.shape[1:], device="cuda")
                    for ss in stepsets:
                        sel = [q for q, (ci, _) in enumerate(ch) if CONDS[ci][4] == ss]
                        si = torch.tensor(sel, device="cuda")
                        sub = lambda c: ([(k_[si], v_[si]) for k_, v_ in c[0]], [m_[si] for m_ in c[1]])  # noqa
                        pick = [0 if i in ss else 1 for i in range(N_STEPS)]
                        xs[si] = flow([sub(cP), sub(cA)], pick, noise1.expand(len(sel), -1, -1), adp)[0]
                    for q, (ci, j) in enumerate(ch):
                        res[s0 + q] = float(proj(xs[q:q + 1], j)[0])

                # commit curves (x-hat at each step) for B's full context and for B's text with A's images
                for j in range(1, n):
                    _, est = flow([ctx_full(j)], [0] * N_STEPS, noise1, adp, commit=True)
                    for i, e in enumerate(est):
                        crow.append(dict(pair=prs[j - 1]["id"], suite=suite, a=a, init=fr["init"], call=c,
                                         t=fr["t"], phase=fr["phase"], step=i, cond="all",
                                         commit=float(proj(e, j)[0])))
                # attention mass / dvc on A's context (rows = pairs), dv for equal-length regions
                REC.update(on=True, rows=[], regions={rg: R[0][rg] for rg in ("img", "instr", "task", "post",
                                                                               "state", "tail")}, dv={})
                REC["regions"]["pre"] = torch.tensor([i for i in R[0]["all"].tolist()
                                                      if i not in set(R[0]["img"].tolist())
                                                      and i < int(R[0]["text"][0])], device="cuda")
                for L, (k, v) in enumerate(kv):
                    for rg in ("img", "post", "state", "tail"):
                        if all(len(R[j][rg]) == len(R[0][rg]) for j in range(1, n)):
                            REC["dv"][(L, rg)] = torch.stack([v[j, R[j][rg]] - v[0, R[0][rg]]
                                                              for j in range(1, n)])
                flow([ctx_A(n - 1)], [0] * N_STEPS, noise1.expand(n - 1, -1, -1), adp)
                REC["on"] = False
                for k_, L, rg, mass, dvc in REC["rows"]:
                    arow.append(dict(suite=suite, a=a, init=fr["init"], call=c, phase=fr["phase"], step=k_,
                                     layer=L, region=rg, mass=mass, dvc=dvc))
            for q, (ci, j) in enumerate(specs):
                rows.append(dict(pair=prs[j - 1]["id"], suite=suite, a=a, init=fr["init"], call=c, t=fr["t"],
                                 phase=fr["phase"], dist=float((aB[j - 1] - aA).norm()), cond=CONDS[ci][0],
                                 proj=res[q]))
            allB = [res[q] for q, (ci, j) in enumerate(specs) if CONDS[ci][0] == "kv_all_all@all"]
            checks.append(dict(init=fr["init"], call=c, manual_vs_sampler=manual_vs_sampler, img_kv_diff=img_diff,
                               all_from_B=float(np.mean(allB))))
        pd.DataFrame(crow).to_csv(out / f"{suite}_a{a}_commit.csv", index=False)
        pd.DataFrame(arow).to_csv(out / f"{suite}_a{a}_attn.csv.gz", index=False)
        (out / f"{suite}_a{a}_checks.json").write_text(json.dumps(checks))
        pd.DataFrame(rows).to_csv(fo, index=False)
        ck = pd.DataFrame(checks).mean().to_dict()
        log(f"  done {len(frames)} frames in {time.time() - t0:.0f}s; checks {ck}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--gpu", type=int, default=6)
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
    ap.add_argument("--chunk", type=int, default=48)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
