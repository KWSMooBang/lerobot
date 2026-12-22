"""T099: open-loop patching screen for Fast-WAM (optional-IDM LIBERO checkpoint), both inference modes.

Same pairs, frames and metric as the π0.5 / MolmoAct2 / GR00T / OFT screens: each frame is a policy-call observation
(agentview + wrist 256², 8-d state) of a π0.5 rollout of instruction A; rows differ only in the instruction.
proj = <a_X - a_A, a_B - a_A> / |a_B - a_A|^2 on the normalized 32x7 action chunk. Video and action noise are seeded
per frame and shared by all rows.

Fast-WAM layout (MoT, 30 layers in each expert, 24 heads x 128): a video expert (Wan2.2 DiT) and an action expert.
The instruction prompt ("A video recorded from a robot's point of view executing the following instruction: <instr>")
goes through T5 (128 tokens, padding zeroed) + 1 proprio token; each expert cross-attends to it through its own text
MLP. Action tokens also self-attend to the video expert's per-layer K/V (the video never sees the actions).
  first_frame mode: video = the current observation only (1 latent frame, 98 tokens), prefilled once at t=0.
  idm mode: 3 latent frames (294 tokens) are first denoised by the video expert (10 steps, frame 0 clamped to the
    observation), then re-encoded at t=0 and prefilled; the action expert denoises 10 steps against that K/V.
So the instruction can reach the actions (a) directly through the action cross-attention (ctx), (b) through the video
K/V of the observation frame (the video expert's cross-attention writes it into the frame-0 tokens), (c) in idm mode
through the generated future frames.

Video K/V sources for B (idm adds the decompositions): full = B's own pipeline; gen = B's generated future frames
prefilled with A's text; txt = A's generated frames prefilled with B's text; vs04 / vs59 = video generated with B's
text only in video steps 0-4 / 5-9 (prefill with A's text). Video regions: all, f0 (observation frame tokens), fut
(generated frames). Context regions: all, instr (instruction tokens), tmpl (template tokens + EOS).
Action denoising steps: sigma 1 -> 0, step 0 is the noisiest.

Run with /data0/woosung/vla_models/venv_fastwam. Frames from frames.json (sc-layout phase26_screen.frames_for).
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
ROOT = "/data0/woosung/vla_models"
FW = f"{ROOT}/src/FastWAM"
CKPT = f"{ROOT}/checkpoints/fastwam_release/libero_optional_idm_2cam224.pt"
STATS = f"{ROOT}/checkpoints/fastwam_release/libero_optional_idm_2cam224_dataset_stats.json"
PROMPT_PREFIX = "A video recorded from a robot's point of view executing the following instruction:"

N_LAYERS = 30
N_STEPS = 10
BANDS = {"all": range(30), "L0-9": range(0, 10), "L10-19": range(10, 20), "L20-29": range(20, 30)}
STEP_SETS = {"all": range(10), "s0-4": range(0, 5), "s5-9": range(5, 10), "s9": range(9, 10), "s0": range(0, 1)}


def conditions(mode: str) -> list[dict]:
    """Each condition: name, vsrc (None or source name), vreg, vlays, creg (None or region), clays, steps."""
    A = lambda **k: dict(vsrc=None, vreg="all", vlays=(), creg=None, clays=(), steps="all") | k  # noqa: E731
    C = [A(name="none"), A(name="all", vsrc="full", vlays=tuple(range(30)), creg="all", clays=tuple(range(30)))]
    for b, lays in BANDS.items():
        C.append(A(name=f"ctx_{b}", creg="all", clays=tuple(lays)))
        C.append(A(name=f"vkv_{b}", vsrc="full", vlays=tuple(lays)))
    for ss in ("s0-4", "s5-9", "s9", "s0"):
        C.append(A(name=f"ctx_all@{ss}", creg="all", clays=tuple(range(30)), steps=ss))
        C.append(A(name=f"vkv_all@{ss}", vsrc="full", vlays=tuple(range(30)), steps=ss))
        C.append(A(name=f"all@{ss}", vsrc="full", vlays=tuple(range(30)), creg="all", clays=tuple(range(30)),
                   steps=ss))
    for rg in ("instr", "tmpl"):
        C.append(A(name=f"ctx_{rg}", creg=rg, clays=tuple(range(30))))
        C.append(A(name=f"vkv+ctx_{rg}", vsrc="full", vlays=tuple(range(30)), creg=rg, clays=tuple(range(30))))
    for L in range(N_LAYERS):
        C.append(A(name=f"ctx_L{L}", creg="all", clays=(L,)))
        C.append(A(name=f"vkv_L{L}", vsrc="full", vlays=(L,)))
    for L in range(0, N_LAYERS, 5):
        C.append(A(name=f"ctx_ge{L}", creg="all", clays=tuple(range(L, 30))))
        C.append(A(name=f"ctx_le{L + 4}", creg="all", clays=tuple(range(0, L + 5))))
        C.append(A(name=f"vkv_ge{L}", vsrc="full", vlays=tuple(range(L, 30))))
        C.append(A(name=f"vkv_le{L + 4}", vsrc="full", vlays=tuple(range(0, L + 5))))
    if mode == "idm":
        for rg in ("f0", "fut"):
            C.append(A(name=f"vkv_{rg}", vsrc="full", vreg=rg, vlays=tuple(range(30))))
            for b in ("L0-9", "L10-19", "L20-29"):
                C.append(A(name=f"vkv_{rg}_{b}", vsrc="full", vreg=rg, vlays=tuple(BANDS[b])))
        for src in ("gen", "txt", "vs04", "vs59"):
            C.append(A(name=f"vkv[{src}]", vsrc=src, vlays=tuple(range(30))))
            C.append(A(name=f"vkv[{src}]+ctx", vsrc=src, vlays=tuple(range(30)), creg="all",
                       clays=tuple(range(30))))
        for rg in ("f0", "fut"):
            C.append(A(name=f"vkv[gen]_{rg}", vsrc="gen", vreg=rg, vlays=tuple(range(30))))
            C.append(A(name=f"vkv[txt]_{rg}", vsrc="txt", vreg=rg, vlays=tuple(range(30))))
    return C


def run(args: argparse.Namespace) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", f"{ROOT}/checkpoints/wan_base")
    os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "true")
    os.environ.setdefault("HF_HOME", "/cache/huggingface")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("LIBERO_CONFIG_PATH", f"{ROOT}/libero_config")
    sys.path[:0] = [FW, f"{FW}/experiments/libero"]
    os.chdir(FW)
    import numpy as np
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    from experiments.libero import eval_libero_single as ev
    from fastwam.models.wan22.wan_video_dit import flash_attention

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    with initialize_config_dir(config_dir=f"{FW}/configs", version_base="1.3"):
        cfg = compose(config_name="sim_libero.yaml", overrides=[
            "task=libero_optional_idm_2cam224_1e-4", f"ckpt={CKPT}", f"EVALUATION.dataset_stats_path={STATS}",
            "EVALUATION.sigma_shift=1.0"])
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda")
    ev._load_model_checkpoint(model, CKPT)
    model = model.to("cuda").eval()
    proc = instantiate(cfg.data.train.processor).eval()
    proc.set_normalizer_from_stats(ev.load_dataset_stats_from_json(STATS))
    mot, vx, ax = model.mot, model.video_expert, model.action_expert
    assert mot.num_layers == N_LAYERS
    H_IN, W_IN = (int(x) for x in cfg.data.train.video_size)
    action_horizon = int(cfg.data.train.num_frames) - 1
    nvf = ev._get_num_video_frames(cfg)
    dt = model.torch_dtype
    fuse = bool(getattr(vx, "fuse_vae_embedding_in_latents", False))
    ts_a, dl_a = model.infer_action_scheduler.build_inference_schedule(
        num_inference_steps=N_STEPS, device="cuda", dtype=dt, shift_override=1.0)
    ts_v, dl_v = model.infer_video_scheduler.build_inference_schedule(
        num_inference_steps=N_STEPS, device="cuda", dtype=dt, shift_override=1.0)
    tk = model.tokenizer
    n_pre = int(tk(PROMPT_PREFIX, return_mask=True, add_special_tokens=True)[1].sum()) - 1  # without EOS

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
    modes = args.modes.split(",")
    log(f"{len(groups)} groups, modes {modes}, conditions {[len(conditions(m)) for m in modes]}")

    @torch.no_grad()
    def encode(sent: str, proprio: Any) -> tuple:
        prompt = f"{PROMPT_PREFIX} {sent}"
        ids, m = tk(prompt, return_mask=True, add_special_tokens=True)
        ids_pre = tk(PROMPT_PREFIX, return_mask=True, add_special_tokens=True)[0]
        assert ids[0, :n_pre].tolist() == ids_pre[0, :n_pre].tolist()
        nv = int(m.sum())
        ctx, cm = model.encode_prompt(prompt)
        ctx, cm = model._append_proprio_to_context(context=ctx, context_mask=cm, proprio=proprio)
        L = ctx.shape[1]
        reg = {"all": torch.ones(L, dtype=torch.bool, device="cuda")}
        reg["instr"] = torch.zeros(L, dtype=torch.bool, device="cuda")
        reg["instr"][n_pre:nv - 1] = True
        reg["tmpl"] = torch.zeros(L, dtype=torch.bool, device="cuda")
        reg["tmpl"][:n_pre] = True
        reg["tmpl"][nv - 1] = True
        return ctx, cm, reg

    @torch.no_grad()
    def prefill(lat: Any, ctx: Any, cm: Any) -> tuple:
        t0 = torch.zeros((lat.shape[0],), dtype=lat.dtype, device="cuda")
        tok_, _t, tmod, vctx, vcm, fr, _f, _h, _w, tpf = vx.prepare(
            x=lat, timestep=t0, context=ctx, context_mask=cm, action=None, fuse_vae_embedding_in_latents=fuse)
        S = int(tok_.shape[1])
        am = model._build_mot_attention_mask(video_seq_len=S, action_seq_len=action_horizon,
                                             video_tokens_per_frame=tpf, device="cuda")
        k, v = mot.prefill_video_cache_tensor(video_tokens=tok_, video_freqs=fr, video_t_mod=tmod,
                                              video_context=vctx, video_context_mask=vcm,
                                              video_attention_mask=am[:S, :S])
        return torch.stack(k)[:, 0], torch.stack(v)[:, 0], am[S:, :], tpf  # (L, S, HD)

    @torch.no_grad()
    def gen_video(ffl: Any, noise_v: Any, ctxs: list, cms: list, pick: list) -> Any:
        lat = noise_v.clone()
        lat[:, :, 0:1] = ffl
        ph, pw = int(vx.patch_size[1]), int(vx.patch_size[2])
        tpf = (lat.shape[3] // ph) * (lat.shape[4] // pw)
        sm = vx.build_video_to_video_mask(video_seq_len=lat.shape[2] * tpf, video_tokens_per_frame=tpf, device="cuda")
        for s, (t, d) in enumerate(zip(ts_v, dl_v)):
            pv = model._denoise_video(latents_video=lat, timestep_video=t.unsqueeze(0).to(dt), context=ctxs[pick[s]],
                                      context_mask=cms[pick[s]], video_self_attn_mask=sm,
                                      fuse_vae_embedding_in_latents=fuse)
            lat = model.infer_video_scheduler.step(pv, d, lat)
            lat[:, :, 0:1] = ffl
        return lat

    @torch.no_grad()
    def act_loop(ctx0: Any, noise_a: Any, SK: Any, SV: Any, sk: Any, vmask: Any, CE: Any, cm: Any, cs: Any, cmask: Any,
                 amask: Any) -> Any:
        """Rows r. SK/SV (nsrc, L, S, HD); sk (steps, r, L) source index (0 = A); vmask (r, S) region.
        CE (nsent, Lc, D) action text embeddings; cs (steps, r, L) sentence index; cmask (r, Lc) region."""
        r = sk.shape[1]
        x = noise_a.expand(r, -1, -1).clone()
        for s, (t, d) in enumerate(zip(ts_a, dl_a)):
            tok_, _t, tmod, _c, ccm, fr = ax.prepare(action_tokens=x, timestep=t.unsqueeze(0).expand(r).to(dt),
                                                     context=ctx0.expand(r, -1, -1),
                                                     context_mask=cm.expand(r, -1))
            h = tok_
            for L in range(N_LAYERS):
                blk = mot.mixtures["action"].blocks[L]
                q, k, v, res, gm, sh, sc, gml, _ = mot._build_expert_attention_io(
                    expert=mot.mixtures["action"], block=blk, x=h, freqs=fr, t_mod=tmod)
                kc = torch.where(vmask[:, :, None], SK[sk[s, :, L], L], SK[0, L][None])
                vc = torch.where(vmask[:, :, None], SV[sk[s, :, L], L], SV[0, L][None])
                mixed = flash_attention(q=q, k=torch.cat([kc, k], 1), v=torch.cat([vc, v], 1),
                                        num_heads=mot.num_heads, ctx_mask=amask)
                ctxL = torch.where(cmask[:, :, None], CE[cs[s, :, L]], CE[0][None])
                h = mot._apply_expert_post_block_tensor(block=blk, residual_x=res, mixed_attn_out=mixed,
                                                         gate_msa=gm, shift_mlp=sh, scale_mlp=sc, gate_mlp=gml,
                                                         context=ctxL, context_mask=ccm)
            pa = ax.post(h)
            x = model.infer_action_scheduler.step(pa, d, x)
        return x.float()

    first = True
    for g in groups:
        suite, a, prs = g["suite"], g["a"], g["pairs"]
        fo = out / f"{suite}_a{a}.csv"
        if fo.exists():
            log(f"{fo.name} exists, skip")
            continue
        frames = g["frames"][: args.limit_frames] if args.limit_frames else g["frames"]
        sents = [prs[0]["instr_a"]] + [p["instr_b"] for p in prs]
        n = len(sents)
        log(f"{suite} A={a} ({sents[0]}): {len(prs)} pairs, {len(frames)} frames")
        rows, checks = [], []
        t_start = time.time()
        for fr in frames:
            d = np.load(fr["wire"])
            c = fr["call"]
            prim = ev._center_crop_resize(np.ascontiguousarray(d["image"][c]), width=W_IN // 2, height=H_IN)
            wri = ev._center_crop_resize(np.ascontiguousarray(d["image2"][c]), width=W_IN // 2, height=H_IN)
            rgb = np.concatenate([prim, wri], axis=1)
            x_img = torch.tensor(rgb).permute(2, 0, 1)[None].to("cuda", dt) * (2.0 / 255.0) - 1.0
            prop = ev._normalize_proprio(d["state"][c].astype(np.float32), proc).to("cuda", dt)
            seed = int(fr["ep_key"]) * 100 + c
            with torch.no_grad():
                ffl = model._encode_input_image_latents_tensor(input_image=x_img, tiled=False)
                enc = [encode(s, prop) for s in sents]
                ctxs, cms = [e[0] for e in enc], [e[1] for e in enc]
                CE = torch.cat([ax.text_embedding(cx) for cx in ctxs])  # (n, Lc, D)
                cm = cms[0]
                noise_a = torch.randn((1, action_horizon, ax.action_dim), generator=torch.Generator().manual_seed(
                    seed), dtype=torch.float32).to("cuda", dt)
                lt = (nvf - 1) // model.vae.temporal_downsample_factor + 1
                noise_v = torch.randn((1, model.vae.model.z_dim, lt, H_IN // model.vae.upsampling_factor,
                                       W_IN // model.vae.upsampling_factor),
                                      generator=torch.Generator().manual_seed(seed), dtype=torch.float32).to("cuda", dt)
            for mode in modes:
                CONDS = conditions(mode)
                srcs: dict[str, list] = {}
                with torch.no_grad():
                    if mode == "first_frame":
                        kv = [prefill(ffl, ctxs[i], cms[i]) for i in range(n)]
                        srcs["full"] = [(kv[i][0], kv[i][1]) for i in range(n)]
                    else:
                        lats = [gen_video(ffl, noise_v, ctxs, cms, [i] * N_STEPS) for i in range(n)]
                        kv = [prefill(lats[i], ctxs[i], cms[i]) for i in range(n)]
                        srcs["full"] = [(kv[i][0], kv[i][1]) for i in range(n)]
                        for j in range(1, n):
                            for nm, lat_, cix in (("gen", lats[j], 0), ("txt", lats[0], j)):
                                k_, v_, _, _ = prefill(lat_, ctxs[cix], cms[cix])
                                srcs.setdefault(nm, [None]).append((k_, v_))
                            for nm, pick in (("vs04", [j] * 5 + [0] * 5), ("vs59", [0] * 5 + [j] * 5)):
                                lv = gen_video(ffl, noise_v, ctxs, cms, pick)
                                k_, v_, _, _ = prefill(lv, ctxs[0], cms[0])
                                srcs.setdefault(nm, [None]).append((k_, v_))
                    amask, tpf = kv[0][2], kv[0][3]
                    S = kv[0][0].shape[1]
                    # source table: 0 = A full; then (src, j) entries
                    keys = [("full", 0)] + [(nm, j) for nm in srcs for j in range(1, n)]
                    SK = torch.stack([srcs[nm][j][0] for nm, j in keys])
                    SV = torch.stack([srcs[nm][j][1] for nm, j in keys])
                    sidx = {kk: i for i, kk in enumerate(keys)}
                    vreg = {"all": torch.ones(S, dtype=torch.bool, device="cuda")}
                    vreg["f0"] = torch.arange(S, device="cuda") < tpf
                    vreg["fut"] = ~vreg["f0"]

                    def run_rows(spec: list) -> Any:
                        r = len(spec)
                        sk = torch.zeros(N_STEPS, r, N_LAYERS, dtype=torch.long, device="cuda")
                        cs = torch.zeros_like(sk)
                        vm = torch.zeros(r, S, dtype=torch.bool, device="cuda")
                        cmk = torch.zeros(r, CE.shape[1], dtype=torch.bool, device="cuda")
                        for q_, (cd, j) in enumerate(spec):
                            st = list(STEP_SETS[cd["steps"]])
                            if cd["vsrc"]:
                                vm[q_] = vreg[cd["vreg"]]
                                for L in cd["vlays"]:
                                    sk[st, q_, L] = sidx[(cd["vsrc"], j)]
                            if cd["creg"]:
                                cmk[q_] = enc[j][2][cd["creg"]]
                                for L in cd["clays"]:
                                    cs[st, q_, L] = j
                        return act_loop(ctxs[0], noise_a, SK, SV, sk, vm, CE, cm, cs, cmk, amask)

                    base = run_rows([(CONDS[1], j) for j in range(n)])  # row 0: "all" from A == A
                    aA = base[0:1]
                    acts = [aA] + [base[j:j + 1] for j in range(1, n)]
                    if first or fr is frames[0]:
                        ref = model.infer_action(prompt=f"{PROMPT_PREFIX} {sents[0]}", input_image=x_img,
                                                 action_horizon=action_horizon, num_video_frames=nvf, proprio=prop,
                                                 num_inference_steps=N_STEPS, sigma_shift=1.0, seed=seed,
                                                 rand_device="cpu", compile_action_infer=False,
                                                 action_infer_mode=mode)["action"].float().cuda()
                        manual_vs_ref = float((ref - aA[0]).abs().max())
                        log(f"  [{mode}] manual vs infer_action max|da| {manual_vs_ref:.2e} (|a| {float(aA.abs().max()):.2f})")
                    first = False

                    def proj(x: Any, j: int) -> float:
                        dB = (acts[j] - aA).flatten()
                        return float(((x - aA).flatten() * dB).sum() / dB.pow(2).sum())

                    specs = [(cd, j) for j in range(1, n) for cd in CONDS]
                    res = np.zeros(len(specs))
                    for s0 in range(0, len(specs), args.chunk):
                        ch = specs[s0:s0 + args.chunk]
                        xs = run_rows(ch)
                        for q_, (cd, j) in enumerate(ch):
                            res[s0 + q_] = proj(xs[q_:q_ + 1], j)
                for q_, (cd, j) in enumerate(specs):
                    rows.append(dict(mode=mode, pair=prs[j - 1]["id"], suite=suite, a=a, init=fr["init"], call=c,
                                     t=fr["t"], phase=fr["phase"], dist=float((acts[j] - aA).norm()),
                                     cond=cd["name"], proj=res[q_]))
                pick = lambda nm: float(np.mean([res[q_] for q_, (cd, j) in enumerate(specs)  # noqa: E731
                                                 if cd["name"] == nm]))
                checks.append(dict(mode=mode, init=fr["init"], call=c, manual_vs_ref=manual_vs_ref,
                                   none=pick("none"), all_from_B=pick("all"),
                                   dist=float(np.mean([float((acts[j] - aA).norm()) for j in range(1, n)]))))
                del srcs, SK, SV
            torch.cuda.empty_cache()
        (out / f"{suite}_a{a}_checks.json").write_text(json.dumps(checks))
        with open(fo, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        for mode in modes:
            cm_ = [c_ for c_ in checks if c_["mode"] == mode]
            ck = {k_: round(float(np.mean([c_[k_] for c_ in cm_])), 4) for k_ in cm_[0] if k_ != "mode"}
            log(f"  done [{mode}] {len(frames)} frames, {time.time() - t_start:.0f}s total; checks {ck}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--gpu", type=int, default=7)
    ap.add_argument("--modes", default="first_frame,idm")
    ap.add_argument("--pair-ids", default="")
    ap.add_argument("--out-name", default="screen")
    ap.add_argument("--limit-a", type=int, default=0)
    ap.add_argument("--limit-frames", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=32)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
