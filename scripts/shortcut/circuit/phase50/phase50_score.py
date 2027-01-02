"""T112 stage 0 offline: agentview (cam1) KV read by expert layer windows, scored on the frames of frames_run.py.

Frames = every query of the ko_wall and ko_img PSG rollouts (serve_dumpall dumps). Per frame, the same fixed noise
(torch.Generator(seed · 1000 + query), as VLA-eval's l1617_collect), the action chunk under VLA-eval's guide_hooks
keep_only specs (read-only import, the exact masking the rollouts used); the expert always reads the wrist (cam2) at
every layer and never the text:
  ko_wall, ko_img, kow_vg_g075 (VLA-eval configs.json)
  add_L<i>   cam1 read at expert layer i only (i = 0..17)
  minus_W<a>-<b>  cam1 read at every layer except the 2-layer window a, b (9 windows)
Score r = ⟨a − a_ko_wall, a_ko_img − a_ko_wall⟩ / ‖a_ko_img − a_ko_wall‖² (first 7 dims, every chunk row; l1617's r).
Attention: guide_hooks attn_log under ko_img and ko_wall (action rows' mass per region and expert layer, after
masking), batches kept homogeneous in (group, phase).
Speed: ko_wall, ko_img (with attn_log) and kow_vg_g075 run through guide_hooks (3 full samples per batch). The 29
keep-only conditions (ko_wall, ko_img again, add_L*, minus_W*) share ONE prefix pass: its cache is repeated K times
along the batch and the expert's pre-hooks mask, per row and layer, the same prefix columns guide_hooks' keep_only
masks (am[..., :P] = where(cols, OPENPI_ATTENTION_MASK_VALUE, am[..., :P]), cols = valid prefix − kept regions).
Their r uses the fast ko_wall / ko_img as reference (same numerics); fast vs guide_hooks ko_wall / ko_img is checked
every batch (score/check.csv).
Optional (4), `score --extra name,... --tag extra` (fast path only, fast ko_wall / ko_img as reference):
  frz_<cond>  <cond>'s reads, cam1 keys / values taken from the prefix pass of the frame's episode-first query (as
              the engine's cam1_src "frozen": the expert's read only, the current prefix pass itself unchanged)
  mB_<cond>   <cond>'s reads; at every layer where cam1 is read, guide_hooks' mass_swap "B" bias: cam1 + cam2
              together get the mass the wrist alone would get at that layer, each keeping its own distribution.
              Check: mB_ko_img vs guide_hooks {ko_img, "mass_swap": "B"} every batch (check.csv).
Head level, `score --heads --stride 2 --tag heads` (fast path only; user's choice 2027-01-03), for l in HEAD_LAYERS and
each expert query head h (8; one KV head):
  hs_L<l>h<h>  cam1 read at layer l by head h only (cam2 every layer, no text)        vs add_L<l> (all heads)
  hn_L<l>h<h>  cam1 read at every layer, except head h at layer l                     vs minus1_L<l> (all heads)
  references add_L<l>, minus1_L<l> (cam1 at every layer but l), ko_wall, ko_img.
  Per-head masking = guide_hooks' head_mask (the region's columns set to OPENPI_ATTENTION_MASK_VALUE on the other
  heads). Check every batch: one hs condition (layer / head cycling) vs guide_hooks {keep_only, head_mask}.

Usage (VLA-eval's venv python):
  CUDA_VISIBLE_DEVICES=1 /workspace/VLA-eval/.venv/bin/python phase50_score.py score [--stride 1 --bs 16 --limit 0]
  /workspace/VLA-eval/.venv/bin/python phase50_score.py summary
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

VE = Path("/workspace/VLA-eval/scripts/shortcut")
OUT = Path("/outputs/VLA-MI/circuit_tracing/phase50_cam1win")
FR = OUT / "frames"
HELP = {("CF-S", 12), ("L-L", 9), ("L-L", 8), ("PP-G", 9), ("PT-G", 2), ("PT-G", 7), ("PP-G", 8)}
HURT = {("PP-O", 0), ("PP-O", 7), ("CF-O", 8), ("CF-O", 6), ("PP-O", 8)}
WEAK = {("PT-G", 2), ("PT-G", 7), ("PP-G", 8), ("PP-O", 8)}
ALL = list(range(18))
HEAD_LAYERS = [0, 12, 13, 14]
CAM2 = {"region": "cam2", "layers": ALL}


def conds(cfg: dict) -> dict[str, dict]:
    c = {"ko_wall": dict(cfg["ko_wall"], attn_log=True), "ko_img": dict(cfg["ko_img"], attn_log=True),
         "kow_vg_g075": cfg["kow_vg_g075"]}
    for i in ALL:
        c[f"add_L{i}"] = {"keep_only": [CAM2, {"region": "cam1", "layers": [i]}]}
    for w in range(9):
        a, b = 2 * w, 2 * w + 1
        c[f"minus_W{a}-{b}"] = {"keep_only": [CAM2, {"region": "cam1", "layers": [L for L in ALL if L not in (a, b)]}]}
    return c


def episodes_index() -> dict[tuple, dict]:
    """(guide, seed, sha1(instruction)[:8]) → episode record (block, task, init, success, steps file)."""
    idx = {}
    for g in ("ko_wall", "ko_img"):
        for ep in sorted((FR / "runs" / f"f-{g}" / "jobs").glob("*/episodes.jsonl")):
            for line in ep.read_text().splitlines():
                e = json.loads(line)
                h = hashlib.sha1(e["instruction"].encode()).hexdigest()[:8]
                idx[(g, int(e["seed"]), h)] = dict(e, _job=str(ep.parent))
    return idx


def grasp_steps(e: dict) -> np.ndarray | None:
    """Per env step, something held by both fingers (the worker's steps npz), or None."""
    hits = list(Path(e["_job"]).glob(f"steps/*/task{int(e['task_id']):02d}/*init{int(e['init_idx']):02d}.npz"))
    if len(hits) != 1:
        return None
    return np.load(hits[0])["grasped"].astype(bool)


def frames(stride: int) -> list[dict]:
    idx = episodes_index()
    out = []
    for g in ("ko_wall", "ko_img"):
        for f in sorted((FR / "dump" / g).glob("*.npz")):
            z = np.load(f)
            seed, instr = int(z["seed"]), str(z["instruction"])
            e = idx.get((g, seed, f.stem.split("_")[1].split(".")[0]))
            if e is None:  # dump written, episode record not yet (a run still going)
                print(f"[skip] no episode record for {f}", flush=True)
                continue
            key = (e["block"], int(e["task_id"]))
            grp = "help" if key in HELP else "hurt" if key in HURT else None
            assert grp is not None, key
            held = grasp_steps(e)
            fcq = int(z["first_close_q"])
            im, im2, sta = z["image"], z["image2"], z["state"]  # npz members decompress on every access: once
            assert int(z["query"][0]) == 0, f
            for j, q in enumerate(z["query"].tolist()):
                if j % stride:
                    continue
                t = int(z["t"][j])
                if held is not None:
                    ph = "post" if t > 0 and bool(held[min(t, len(held)) - 1]) else "pre"
                else:
                    ph = "post" if 0 <= fcq < q else "pre"
                out.append(dict(src=g, block=key[0], task=key[1], init=int(e["init_idx"]), seed=seed, q=int(q), t=t,
                                fcq=fcq, phase=ph, group=grp, weak=int(key in WEAK), success=int(bool(e["success"])),
                                instruction=instr, image=im[j], image2=im2[j], state=sta[j],
                                image_f0=im[0], image2_f0=im2[0], state_f0=sta[0]))
    return out


def score(a: argparse.Namespace) -> None:
    import torch

    sys.path[:0] = [str(VE), str(VE / "serve"), str(VE / "kvmask"), str(VE / "kvmask" / "guide_any")]
    import guide_hooks as gh  # VLA-eval's, read-only
    from engine import load_any
    from lerobot.utils.constants import OBS_STATE

    fr = frames(a.stride)
    fr.sort(key=lambda r: (r["group"], r["phase"], r["block"], r["task"], r["src"], r["init"], r["q"]))
    if a.limit:
        fr = fr[:: max(1, len(fr) // a.limit)][: a.limit]
    print(f"{len(fr)} frames ({time.strftime('%H:%M:%S')})", flush=True)
    cfg = json.loads((VE / "kvmask" / "guide" / "configs.json").read_text())
    C = conds(cfg)
    L = load_any("openpi:pi05_libero", None, "libero_object", 5, "cuda")
    pol, pre = L.policy, L.pre

    def batch(rs: list[dict], f0: bool = False) -> dict:
        """f0: rows B.. are each frame's episode-first query (same instruction), for frz_* conditions."""
        if f0:
            rs = rs + [dict(r, image=r["image_f0"], image2=r["image2_f0"], state=r["state_f0"]) for r in rs]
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

    from ko_hooks import N_IMG_TOK
    from lerobot.policies.common.vla_utils import OPENPI_ATTENTION_MASK_VALUE
    from lerobot.policies.pi05 import modeling_pi05 as mp
    from transformers.cache_utils import DynamicCache
    from transformers.models.gemma.modeling_gemma import apply_rotary_pos_emb

    model = pol.model
    expert = model.paligemma_with_expert.gemma_expert.model.layers
    FAST = {"ko_wall": cfg["ko_wall"], "ko_img": cfg["ko_img"]}
    NH = expert[0].self_attn.config.num_attention_heads
    if a.heads:
        for Lh in HEAD_LAYERS:
            FAST[f"add_L{Lh}"] = C[f"add_L{Lh}"]
            FAST[f"minus1_L{Lh}"] = {"keep_only": [CAM2, {"region": "cam1", "layers": [L for L in ALL if L != Lh]}]}
        for Lh in HEAD_LAYERS:
            for hh in range(NH):
                FAST[f"hs_L{Lh}h{hh}"] = {"keep_only": C[f"add_L{Lh}"]["keep_only"],
                                          "head_off": {Lh: [x for x in range(NH) if x != hh]}}
                FAST[f"hn_L{Lh}h{hh}"] = {"keep_only": cfg["ko_img"]["keep_only"], "head_off": {Lh: [hh]}}
    elif a.extra:
        for n in a.extra.split(","):
            kind, base = n.split("_", 1)
            assert kind in ("frz", "mB") and base in C and "keep_only" in C[base], n
            FAST[n] = {"keep_only": C[base]["keep_only"], kind: True}
    else:
        FAST.update({k: v for k, v in C.items() if k.startswith(("add_L", "minus_W"))})
    for v in FAST.values():
        assert set(v) <= {"keep_only", "frz", "mB", "head_off"}, v
    need_f0 = any(v.get("frz") for v in FAST.values())
    fst: dict = {"cols": None, "mb": None, "reg": None, "cache": None, "hc": {}}
    fstats: dict = defaultdict(float)

    def fhook(Ly: int):
        def h(m, args, kwargs):
            am = kwargs["attention_mask"].clone()
            cols = fst["cols"][Ly]
            P = cols.shape[-1]
            neg = torch.as_tensor(OPENPI_ATTENTION_MASK_VALUE, dtype=am.dtype, device=am.device)
            am[..., :P] = torch.where(cols[:, None, None, :], neg, am[..., :P])
            hc = fst["hc"].get(Ly)  # (R, H, P): cam1 columns masked per head on rows with a head_off at this layer
            if hc is not None:
                am = am.expand(am.shape[0], hc.shape[1], *am.shape[2:]).clone()
                am[..., :P] = torch.where(hc[:, :, None, :], neg, am[..., :P])
                fstats["head_off_rows"] += float(hc.any(-1).any(-1).sum())
            mb = fst["mb"][Ly]  # (R,) rows of mB_* conditions that read cam1 at this layer
            if bool(mb.any()):  # guide_hooks mass_swap_mask "B", on those rows only
                hs = args[0] if args else kwargs["hidden_states"]
                q = m.q_proj(hs).view(*hs.shape[:-1], -1, m.head_dim).transpose(1, 2)
                k = m.k_proj(hs).view(*hs.shape[:-1], -1, m.head_dim).transpose(1, 2)
                cos, sin = kwargs["position_embeddings"]
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                keys = torch.cat([fst["cache"].layers[Ly].keys, k], 2).float()
                keys = keys.repeat_interleave(q.shape[1] // keys.shape[1], 1)
                logits = (q.float() @ keys.transpose(-1, -2)) * m.scaling + am.float()  # (R, H, S, P + S)
                fneg = torch.finfo(torch.float32).min
                w, c1 = fst["reg"]["cam2"][:, None, None, :], fst["reg"]["cam1"][:, None, None, :]
                lw = logits[..., :P].masked_fill(~w, fneg).logsumexp(-1)  # (R, H, S)
                la = logits[..., :P].masked_fill(~c1, fneg).logsumexp(-1)
                bias = (lw - torch.logaddexp(lw, la)) * mb[:, None, None].float()
                H, S = logits.shape[1], logits.shape[2]
                out = am.float().expand(am.shape[0], H, S, am.shape[-1]).clone()
                out[..., :P] = out[..., :P] + (w | c1).float() * bias[..., None]
                am = out.to(am.dtype)
                fstats["mB_bias_sum"] += float(bias.sum() / (H * S))
                fstats["mB_rows"] += float(mb.sum())
            kwargs["attention_mask"] = am
            return args, kwargs
        return h

    def fast_sample(images, img_masks, tokens, masks, states=None, state_masks=None, noise=None, **kw):
        """sample_actions with one prefix pass, then every FAST condition as K × B rows (K ≤ --kchunk per pass)."""
        noise = noise.to(device=tokens.device, dtype=torch.float32)
        pe, ppm, pam = model.embed_prefix(images, img_masks, tokens, masks, states, state_masks)
        p4 = model._prepare_attention_masks_4d(mp.make_att_2d_masks(ppm, pam),
                                               dtype=pe.dtype if model.use_typed_attention_masks else None)
        model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
        _, pkv = model.paligemma_with_expert.forward(attention_mask=p4, position_ids=torch.cumsum(ppm, dim=1) - 1,
                                                     past_key_values=None, inputs_embeds=[pe, None], use_cache=True)
        kv = [(k, v, sw) for k, v, sw in pkv]
        B = noise.shape[0]
        f0kv = None
        if ppm.shape[0] == 2 * B:  # rows B.. = episode-first queries: their cam1 keys / values, then dropped
            f0kv = [(k[B:, :, :N_IMG_TOK], v[B:, :, :N_IMG_TOK]) for k, v, _ in kv]
            kv = [(k[:B], v[:B], sw) for k, v, sw in kv]
            ppm = ppm[:B]
        assert ppm.shape[0] == B
        P = ppm.shape[1]
        pad = ppm.bool()
        ar = torch.arange(P, device=pad.device)[None]
        reg = {"cam1": pad & (ar < N_IMG_TOK), "cam2": pad & (ar >= N_IMG_TOK) & (ar < 2 * N_IMG_TOK)}
        assert bool(reg["cam1"].sum(-1).eq(N_IMG_TOK).all()), "cam1 must be prefix columns 0..255 on every row"
        names, outs = list(FAST), []
        hs = [expert[Ly].self_attn.register_forward_pre_hook(fhook(Ly), with_kwargs=True) for Ly in ALL]
        try:
            for s0 in range(0, len(names), a.kchunk):
                nm = names[s0:s0 + a.kchunk]
                K = len(nm)
                cols = torch.zeros(len(ALL), K * B, P, dtype=torch.bool, device=pad.device)
                mb = torch.zeros(len(ALL), K * B, dtype=torch.bool, device=pad.device)
                for ci, n in enumerate(nm):
                    for Ly in ALL:
                        kept = torch.zeros_like(pad)
                        c1 = False
                        for e in FAST[n]["keep_only"]:
                            if Ly in e["layers"]:
                                kept |= reg[e["region"]]
                                c1 |= e["region"] == "cam1"
                        cols[Ly, ci * B:(ci + 1) * B] = pad & ~kept
                        mb[Ly, ci * B:(ci + 1) * B] = bool(FAST[n].get("mB")) and c1
                cache = DynamicCache(tuple((k.repeat(K, 1, 1, 1), v.repeat(K, 1, 1, 1), sw) for k, v, sw in kv))
                for ci, n in enumerate(nm):
                    if FAST[n].get("frz"):
                        assert f0kv is not None, "frz_* needs the episode-first rows (batch(..., f0=True))"
                        for Ly, (fk, fv) in enumerate(f0kv):
                            cache.layers[Ly].keys[ci * B:(ci + 1) * B, :, :N_IMG_TOK] = fk
                            cache.layers[Ly].values[ci * B:(ci + 1) * B, :, :N_IMG_TOK] = fv
                        fstats["frz_rows"] += B
                ppk = ppm.repeat(K, 1)
                hc = {}
                for ci, n in enumerate(nm):
                    for Ly, hs_off in FAST[n].get("head_off", {}).items():
                        if Ly not in hc:
                            hc[Ly] = torch.zeros(K * B, NH, P, dtype=torch.bool, device=pad.device)
                        hc[Ly][ci * B:(ci + 1) * B, hs_off] = reg["cam1"][:, None, :]
                fst.update(cols=cols, mb=mb, cache=cache, reg={r: m_.repeat(K, 1) for r, m_ in reg.items()}, hc=hc)
                o = mp.euler_integrate(
                    lambda x, t: model.denoise_step(prefix_pad_masks=ppk, past_key_values=cache, x_t=x, timestep=t),
                    noise.repeat(K, 1, 1), model.config.num_inference_steps,
                    precompute_times=model.precompute_denoise_times)
                outs.append(o)
                del cache
        finally:
            fst.update(cols=None, mb=None, cache=None, reg=None, hc={})
            for h in hs:
                h.remove()
        return torch.cat(outs)  # (len(FAST) · B, chunk, max_action_dim), condition-major

    def run_fast(b: dict, nz: torch.Tensor) -> dict:
        orig = model.sample_actions
        model.sample_actions = fast_sample
        try:
            with torch.inference_mode():
                pol.reset()
                o = pol.predict_action_chunk(b, noise=nz).float().cpu()
        finally:
            del model.sample_actions
        assert model.sample_actions == orig
        B = nz.shape[0]
        return {n: o[i * B:(i + 1) * B] for i, n in enumerate(FAST)}

    def run(spec: dict, b: dict, nz: torch.Tensor) -> tuple:
        h = gh.attach_guide(pol, spec)
        with torch.inference_mode():
            pol.reset()
            o = pol.predict_action_chunk(b, noise=nz).float().cpu()
        st = dict(h["stats"])
        pol._guide_detach()
        return o, st

    rows, attn, chk = [], [], []
    keys = ["src", "block", "task", "init", "seed", "q", "t", "fcq", "phase", "group", "weak", "success"]
    # batches homogeneous in (group, phase) for the attention statistics
    chunks = []
    for _, grp in __import__("itertools").groupby(fr, key=lambda r: (r["group"], r["phase"])):
        grp = list(grp)
        chunks += [grp[i:i + a.bs] for i in range(0, len(grp), a.bs)]
    # resumable parts: chunk ci belongs to part ci % nparts; every finished chunk is appended to
    # score[_tag]/parts/p<part>of<nparts>/*.csv and its index to done.txt (a restart skips those); `merge` joins parts
    sd = score_dir(a)
    pdir = sd / "parts" / f"p{a.part}of{a.nparts}"
    pdir.mkdir(parents=True, exist_ok=True)
    done = {int(x) for x in (pdir / "done.txt").read_text().split()} if (pdir / "done.txt").exists() else set()
    mine = [ci for ci in range(len(chunks)) if ci % a.nparts == a.part and ci not in done]
    print(f"{len(chunks)} chunks, part {a.part}/{a.nparts}: {len(mine)} to do, {len(done)} done before", flush=True)
    (pdir / "meta.json").write_text(json.dumps({"n_chunks": len(chunks), "bs": a.bs, "stride": a.stride,
                                                "limit": a.limit, "extra": a.extra, "n_frames": len(fr)}))

    def flush(ci: int) -> None:
        for name, data in (("frames.csv", rows), ("attn_batches.csv", attn), ("check.csv", chk)):
            if data:
                f = pdir / name
                new = not f.exists()
                with open(f, "a", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(data[0]))
                    if new:
                        w.writeheader()
                    w.writerows(data)
                data.clear()
        with open(pdir / "done.txt", "a") as fh:
            fh.write(f"{ci}\n")

    t0 = time.time()
    for ni, ci in enumerate(mine):
        rs = chunks[ci]
        b, nz = batch(rs), noise_for(rs)
        if a.extra or a.heads:
            F = run_fast(batch(rs, f0=True) if need_f0 else b, nz)
            w, i_ = F["ko_wall"], F["ko_img"]
            df = (i_ - w)[..., :7].flatten(1)
            den = (df * df).sum(-1)
            for nm, at in F.items():
                dot = ((at - w)[..., :7].flatten(1) * df).sum(-1)
                for j, r in enumerate(rs):
                    rows.append({**{k: r[k] for k in keys}, "cond": nm, "ref": "fast", "dot": float(dot[j]),
                                 "den": float(den[j]), "r": float(dot[j] / den[j]) if den[j] > 0 else float("nan")})
            if a.heads:  # one hs condition per batch vs guide_hooks' own head_mask
                Lh, hh = HEAD_LAYERS[ci % len(HEAD_LAYERS)], (ci // len(HEAD_LAYERS)) % NH
                gm = run({"keep_only": C[f"add_L{Lh}"]["keep_only"],
                          "head_mask": [{"layers": [Lh], "region": "cam1", "heads": [hh]}]}, b, nz)[0]
                fm = F[f"hs_L{Lh}h{hh}"]
                gdf = (i_ - w)[..., :7].flatten(1)
                for j, r in enumerate(rs):
                    chk.append({**{k: r[k] for k in keys}, "check": f"hs_L{Lh}h{hh}",
                                "maxabs": float((fm[j] - gm[j]).abs().max()),
                                "r_fast": float(((fm[j] - w[j])[..., :7].flatten() * gdf[j]).sum() / (gdf[j] * gdf[j]).sum()),
                                "r_guide": float(((gm[j] - w[j])[..., :7].flatten() * gdf[j]).sum() / (gdf[j] * gdf[j]).sum())})
            if "mB_ko_img" in F:  # the fast mass-swap vs guide_hooks' own
                gm = run({"keep_only": cfg["ko_img"]["keep_only"], "mass_swap": "B"}, b, nz)[0]
                for j, r in enumerate(rs):
                    chk.append({**{k: r[k] for k in keys}, "mB_ko_img_maxabs": float((F["mB_ko_img"][j] - gm[j]).abs().max()),
                                "ko_img_vs_wall_maxabs": float((i_[j] - w[j]).abs().max())})
            flush(ci)
            if ni % 10 == 0 or ni == len(mine) - 1:
                el = time.time() - t0
                print(f"batch {ni + 1}/{len(mine)} {el:.0f}s (~{el / (ni + 1) * (len(mine) - ni - 1) / 60:.0f} min "
                      f"left) {dict(fstats)}", flush=True)
            continue
        aw, sw = run(C["ko_wall"], b, nz)
        ai, si = run(C["ko_img"], b, nz)
        avg = run(C["kow_vg_g075"], b, nz)[0]
        F = run_fast(b, nz)
        for ref, (w, i_) in (("guide", (aw, ai)), ("fast", (F["ko_wall"], F["ko_img"]))):
            df = (i_ - w)[..., :7].flatten(1)
            den = (df * df).sum(-1)
            todo = {"kow_vg_g075": avg} if ref == "guide" else F
            for nm, at in todo.items():
                dot = ((at - w)[..., :7].flatten(1) * df).sum(-1)
                for j, r in enumerate(rs):
                    rows.append({**{k: r[k] for k in keys}, "cond": nm, "ref": ref,
                                 "dot": float(dot[j]), "den": float(den[j]),
                                 "r": float(dot[j] / den[j]) if den[j] > 0 else float("nan")})
        gdf = (ai - aw)[..., :7].flatten(1)
        for j, r in enumerate(rs):
            chk.append({**{k: r[k] for k in keys},
                        "wall_maxabs": float((F["ko_wall"][j] - aw[j]).abs().max()),
                        "img_maxabs": float((F["ko_img"][j] - ai[j]).abs().max()),
                        "guide_diff_norm": float(gdf[j].norm()),
                        "fast_img_r_on_guide": float(((F["ko_img"][j] - aw[j])[..., :7].flatten() * gdf[j]).sum()
                                                     / (gdf[j] * gdf[j]).sum().clamp_min(1e-12)),
                        "fast_wall_r_on_guide": float(((F["ko_wall"][j] - aw[j])[..., :7].flatten() * gdf[j]).sum()
                                                      / (gdf[j] * gdf[j]).sum().clamp_min(1e-12))})
        for g, st in (("ko_wall", sw), ("ko_img", si)):
            n = max(st.get("attn_calls", 1), 1)
            rec = {"chunk": ci, "group": rs[0]["group"], "phase": rs[0]["phase"], "n": len(rs), "guide": g}
            for Ly in ALL:
                for reg in ("cam1", "cam2", "text"):
                    rec[f"{reg}_L{Ly}"] = st.get(f"attn_{reg}_L{Ly}", float("nan")) / n
            attn.append(rec)
        flush(ci)
        if ni % 10 == 0 or ni == len(mine) - 1:
            el = time.time() - t0
            print(f"batch {ni + 1}/{len(mine)} {el:.0f}s (~{el / (ni + 1) * (len(mine) - ni - 1) / 60:.0f} min left)",
                  flush=True)
    if a.nparts == 1:
        merge(a)


def merge(a: argparse.Namespace) -> None:
    """Join every part of score[_tag]/parts/ into score[_tag]/*.csv (all chunks must be done), then summary."""
    import pandas as pd

    sd = score_dir(a)
    parts = sorted((sd / "parts").glob("p*of*"))
    n = {json.loads((p / "meta.json").read_text())["n_chunks"] for p in parts}
    assert len(n) == 1, n
    done = set()
    for p in parts:
        done |= {int(x) for x in (p / "done.txt").read_text().split()}
    assert done == set(range(n.pop())), f"chunks missing: {len(done)} done"
    key = {"frames.csv": ["src", "block", "task", "init", "seed", "q", "cond", "ref"],
           "check.csv": ["src", "block", "task", "init", "seed", "q"], "attn_batches.csv": ["chunk", "guide"]}
    for name, k in key.items():
        fs = [p / name for p in parts if (p / name).exists()]
        if not fs:
            continue
        d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
        if k:
            d = d.drop_duplicates(k, keep="last")
        d.to_csv(sd / name, index=False)
        print(name, len(d), flush=True)
    summary(a)


def score_dir(a: argparse.Namespace) -> Path:
    return OUT / (f"score_{a.tag}" if a.tag else "score")


def summary(a: argparse.Namespace) -> None:
    import pandas as pd

    sd = score_dir(a)
    df = pd.read_csv(sd / "frames.csv")
    ok = df.den > 1e-6
    out = []
    for (grp, ph, c), d in df[ok].groupby(["group", "phase", "cond"]):
        out.append(dict(group=grp, phase=ph, cond=c, frames=len(d), median_r=d.r.median(),
                        q25=d.r.quantile(0.25), q75=d.r.quantile(0.75), pooled_r=d["dot"].sum() / d["den"].sum()))
    for (grp, c), d in df[ok].groupby(["group", "cond"]):
        out.append(dict(group=grp, phase="all", cond=c, frames=len(d), median_r=d.r.median(),
                        q25=d.r.quantile(0.25), q75=d.r.quantile(0.75), pooled_r=d["dot"].sum() / d["den"].sum()))
    t = pd.DataFrame(out)
    t.to_csv(sd / "summary_r.csv", index=False, float_format="%.3f")
    order = ["ko_wall", "ko_img", "kow_vg_g075"] + [f"add_L{i}" for i in ALL] + [f"minus_W{2 * w}-{2 * w + 1}"
                                                                                 for w in range(9)]
    wide = t.pivot_table(index="cond", columns=["group", "phase"], values="median_r")
    wide = wide.reindex([c for c in order if c in wide.index] + [c for c in wide.index if c not in order])
    wide.to_csv(sd / "median_r_wide.csv", float_format="%.3f")
    print(wide.round(3).to_string())
    if not (sd / "attn_batches.csv").exists():
        return
    at = pd.read_csv(sd / "attn_batches.csv")
    cols = [c for c in at.columns if c.startswith(("cam1_", "cam2_"))]  # "text_" is not an attn_log region (NaN)
    m = at.groupby(["guide", "group", "phase"]).apply(lambda d: (d[cols].mul(d.n, axis=0)).sum() / d.n.sum())
    m.to_csv(sd / "attn_mass.csv", float_format="%.4f")
    print(m[[f"cam1_L{i}" for i in ALL]].round(3).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["score", "merge", "summary"])
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--kchunk", type=int, default=10, help="fast conditions per expanded denoising pass")
    ap.add_argument("--extra", default="", help="optional (4): frz_<cond>,mB_<cond>,... (fast path only)")
    ap.add_argument("--tag", default="", help="output to score_<tag>/ instead of score/")
    ap.add_argument("--heads", action="store_true", help="head-level conditions (HEAD_LAYERS × query heads)")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    a = ap.parse_args()
    {"score": score, "merge": merge, "summary": summary}[a.cmd](a)


if __name__ == "__main__":
    main()
