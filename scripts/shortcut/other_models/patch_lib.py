"""Closed-loop context patching for MolmoAct2-LIBERO and GR00T N1.7 LIBERO (T096 / T097), used by loaders.py.

The same mechanics as the open-loop screens (molmoact2_screen.py, groot_screen.py): the action generator's
cross-attention has no positions on the context side, so a patched context is A's tokens outside a region plus
B's tokens inside it.

Spec keys (JSON):
  source_map  {instruction A: instruction B}
  region      MolmoAct2: all | img | text | task | instr | post | state | tail
              GR00T:     all | img | text | instr | tail | wrap
  layers      MolmoAct2 LLM layers (= action-expert blocks) to patch, default all 36
  part        MolmoAct2: kv (default) | k | v  (k / v only for equal-length regions)
  stage       GR00T: vl (after the vl self-attention, default) | feat (layer-16 features, before it)
  blocks      GR00T cross-attention blocks (even ids 0..30) to patch, default all
  steps       denoising steps that read the patched context, default all
  when        all (default) | pre | post (nothing / something held at the call)
"""

from __future__ import annotations

import json
import os
from typing import Any

import torch


def _active(spec: dict) -> bool:
    when = spec.get("when", "all")
    if when == "all":
        return True
    import patch_hooks

    held = bool(patch_hooks.CALL_STATE.get("grasped"))
    return held if when == "post" else not held


class _Log:
    def __init__(self, path: str | None) -> None:
        self.path, self.n, self.patched = path, 0, 0

    def tick(self, patched: bool) -> None:
        self.n += 1
        self.patched += int(patched)
        if self.path:
            with open(self.path, "w") as f:
                json.dump({"calls": self.n, "patched": self.patched}, f)


def attach(policy: Any, kind: str, spec: dict, log_path: str | None = None) -> None:
    (_attach_molmoact2 if kind == "molmoact2" else _attach_groot)(policy, spec, _Log(log_path))


# ------------------------------------------------------------------------------------------ MolmoAct2


def molmoact2_regions(ids: Any, tt: Any, enc: Any, tok: Any) -> dict:
    """Token positions of the MolmoAct2 prompt regions (see molmoact2_screen.py)."""
    ids_l = ids.tolist()
    n = len(ids_l)
    tid = tok.convert_tokens_to_ids
    img = torch.nonzero(tt).flatten()
    u = next(i for i in range(int(img[-1]) + 1, n) if ids_l[i] == tid("<|im_start|>"))
    s_setup = ids_l.index(tid("<setup_start>"))
    post0 = s_setup - 4
    assert tok.decode([ids_l[post0]]) == " The" and tok.decode(ids_l[u + 3:u + 7]) == "The task is to"
    st0, st1 = ids_l.index(tid("<state_start>")), ids_l.index(tid("<state_end>"))
    valid = torch.nonzero(enc).flatten().tolist()
    last = valid[-1]
    tail0 = next(i for i in range(st1, n) if tok.decode([ids_l[i]]) == " Given")
    dev = ids.device

    def rng(a: int, b: int) -> Any:
        return torch.tensor([i for i in range(a, b + 1) if enc[i]], device=dev)

    return {"all": torch.tensor(valid, device=dev), "img": img.to(dev), "text": rng(u, last),
            "task": rng(u + 3, post0 - 1), "instr": rng(u + 7, post0 - 2), "post": rng(post0, last),
            "state": rng(st0, st1), "tail": rng(tail0, last)}


def _attach_molmoact2(pol: Any, spec: dict, log: _Log) -> None:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(snapshot_download("allenai/MolmoAct2-LIBERO"), trust_remote_code=True)
    bb = pol._backbone()
    ae = bb._require_action_expert()
    n_layers = len(ae.blocks)
    rg = spec["region"]
    layers = set(spec.get("layers") or range(n_layers))
    part = spec.get("part", "kv")
    n_steps = int(bb.config.flow_matching_num_steps)
    steps = set(spec.get("steps") or range(n_steps))
    orig = pol.predict_action_chunk
    mask_on = bool(bb.config.mask_action_dim_padding)

    def mask_dims(x: Any, adp: Any) -> Any:
        return bb._mask_action_dim_tensor(x, action_dim_is_pad=adp, enabled=mask_on)

    def additive(m: Any) -> Any:
        return (~m)[:, None, None, :].float() * torch.finfo(torch.float32).min

    def context(batch: dict) -> tuple:
        mi = pol._model_inputs(batch)
        out = bb(**mi, use_cache=True)
        raw = bb._extract_kv_states(out.past_key_values)
        enc = bb._get_encoder_attention_mask(mi["input_ids"], mi.get("attention_mask"))
        kv = ae._prepare_kv_context(raw)
        return kv, enc[0], molmoact2_regions(mi["input_ids"][0], batch["token_type_ids"][0], enc[0], tok)

    def chunk(batch: dict, *, noise: Any = None, **kw: Any) -> Any:
        if not _active(spec):
            log.tick(False)
            return orig(batch, noise=noise, **kw)
        log.tick(True)
        device = next(pol.parameters()).device
        with torch.inference_mode(), pol._autocast_context():
            if noise is None:
                gen = pol._rollout_generator_for_inputs(batch, batch_size=1, device=device)
                noise = torch.randn((1, pol._generation_action_horizon(), int(bb.config.max_action_dim)),
                                    device=device, dtype=ae.action_embed.weight.dtype, generator=gen)
            adp = batch.get("action_dim_is_pad")
            kvA, encA, RA = context(batch)
            kvB, _, RB = context(pol._sc_src)
            iA, iB = RA[rg], RB[rg]
            S0 = encA.shape[0]
            if part == "kv":
                mA = torch.zeros(1, S0 + len(iB), dtype=torch.bool, device=device)
                mA[0, :S0] = encA
                mP = mA.clone()
                mP[0, iA] = False
                mP[0, S0:] = True
            else:
                assert len(iA) == len(iB), (rg, len(iA), len(iB))
                mA = mP = encA[None]
            ctxA, ctxP = ([], []), ([], [])
            for L, ((kA, vA), (kB, vB)) in enumerate(zip(kvA, kvB, strict=True)):
                if part == "kv":
                    kk, vv = torch.cat([kA, kB[:, iB]], 1), torch.cat([vA, vB[:, iB]], 1)
                    ctxA[0].append((kk, vv))
                    ctxA[1].append(additive(mA))
                    ctxP[0].append((kk, vv))
                    ctxP[1].append(additive(mP if L in layers else mA))
                else:
                    ctxA[0].append((kA, vA))
                    ctxA[1].append(additive(mA))
                    kk, vv = kA.clone(), vA.clone()
                    if L in layers:
                        if part == "k":
                            kk[:, iA] = kB[:, iB]
                        else:
                            vv[:, iA] = vB[:, iB]
                    ctxP[0].append((kk, vv))
                    ctxP[1].append(additive(mA))
            ts = [torch.full((1,), i / n_steps, device=device, dtype=torch.float32) for i in range(n_steps)]
            mods = ae.get_or_prepare_modulation_cache(ts, cache_key=(n_steps, 1, device, torch.float32))
            rope = ae.blocks[0].self_attn.rope.build_cache(seq_len=noise.shape[1], device=device,
                                                            dtype=torch.float32)
            x_t = mask_dims(noise.to(torch.float32), adp)
            for i in range(n_steps):
                kvs, masks = ctxP if i in steps else ctxA
                m = mods[i]
                x = ae.action_embed(x_t)
                for L, block in enumerate(ae.blocks):
                    x = block(x, m.conditioning, cross_kv=kvs[L], self_attn_mask=None, attn_mask=masks[L],
                              is_causal=ae.config.causal_attn, modulation=m.block_modulations[L], rope_cache=rope)
                vel = mask_dims(ae.final_layer(x, m.conditioning, modulation=m.final_modulation), adp)
                x_t = mask_dims(x_t + vel / n_steps, adp)
        return x_t[:, : pol.config.n_action_steps, : pol._output_action_dim(batch)].to(torch.float32)

    pol.predict_action_chunk = chunk


# ------------------------------------------------------------------------------------------ GR00T N1.7


def _attach_groot(pol: Any, spec: dict, log: _Log) -> None:
    import torch.nn.functional as F  # noqa: N812
    from transformers import AutoTokenizer
    from transformers.feature_extraction_utils import BatchFeature

    from lerobot.policies.common.flow_matching import sample_noise

    tk = AutoTokenizer.from_pretrained(os.environ["SC_GROOT_PROC"])
    VE, IME = tk.convert_tokens_to_ids("<|vision_end|>"), tk.convert_tokens_to_ids("<|im_end|>")
    gm = pol._groot_model
    ah = gm.action_head
    dit = ah.model
    n_blocks = len(dit.transformer_blocks)
    cross = list(range(0, n_blocks, 2))
    rg = spec["region"]
    stage = spec.get("stage", "vl")
    blocks = set(spec.get("blocks") or cross)
    nst = ah.num_inference_timesteps
    steps = set(spec.get("steps") or range(nst))
    orig = gm.get_action

    def regions(ids: list, im: Any) -> dict:
        last_ve = max(i for i, x in enumerate(ids) if x == VE)
        ime = ids.index(IME, last_ve)
        T = len(ids)
        r = {"all": list(range(T)), "img": torch.nonzero(im).flatten().tolist(),
             "text": torch.nonzero(~im).flatten().tolist(), "instr": list(range(last_ve + 1, ime)),
             "tail": list(range(ime, T)), "wrap": [i for i in range(last_ve + 1) if not bool(im[i])]}
        return {k: torch.tensor(v, device=im.device, dtype=torch.long) for k, v in r.items()}

    def get_action(inputs: dict, options: Any = None, *, noise: Any = None) -> Any:
        if options is not None or not _active(spec):
            log.tick(False)
            return orig(inputs, options, noise=noise)
        log.tick(True)
        giB = pol._filter_groot_inputs(pol._sc_src, include_action=False)
        binA, ain = gm.prepare_input(inputs)
        binB, _ = gm.prepare_input(giB)
        boA, boB = gm.backbone(binA), gm.backbone(binB)
        fA, fB = boA.backbone_features, boB.backbone_features
        imA, imB = boA.image_mask[0], boB.image_mask[0]
        RA = regions(binA["input_ids"][0].tolist(), imA)
        RB = regions(binB["input_ids"][0].tolist(), imB)
        vA = ah.vl_self_attention(ah.vlln(fA))
        if stage == "feat":
            keep = torch.ones(fA.shape[1], dtype=torch.bool, device=fA.device)
            keep[RA[rg]] = False
            mix = torch.cat([fA[0][keep], fB[0][RB[rg]]])[None]
            encP = ah.vl_self_attention(ah.vlln(mix))
            imP = torch.cat([imA[keep], imB[RB[rg]]])[None]
            vaP = torch.ones_like(imP)
            encA_, imA_, vaA_ = vA, imA[None], torch.ones_like(imA[None])
        else:
            vB = ah.vl_self_attention(ah.vlln(fB))
            iB = RB[rg]
            encP = torch.cat([vA, vB[:, iB]], 1)
            imP = torch.cat([imA, imB[iB]])[None]
            vaP = torch.ones_like(imP)
            vaP[0, RA[rg]] = False
            encA_ = encP
            imA_ = imP
            vaA_ = torch.zeros_like(imP)
            vaA_[0, : vA.shape[1]] = True
        state_feat = ah.state_encoder(ain.state.view(ain.state.shape[0], 1, -1), ain.embodiment_id)
        emb = ain.embodiment_id
        if noise is None:
            noise = sample_noise((1, ah.config.action_horizon, ah.action_dim), vA.device, dtype=vA.dtype)
        x_t = noise.to(torch.float32).clone()
        for k in range(nst):
            t_disc = int(k / float(nst) * ah.num_timestep_buckets)
            tt = torch.full((1,), t_disc, device=vA.device)
            af = ah.action_encoder(x_t.to(state_feat.dtype), tt, emb)
            if ah.config.add_pos_embed:
                af = af + ah.position_embedding(torch.arange(af.shape[1], device=af.device)).unsqueeze(0)
            h = torch.cat((state_feat, af), dim=1).contiguous()
            temb = dit.timestep_encoder(tt)
            for b, block in enumerate(dit.transformer_blocks):
                if b % 2 == 1:
                    h = block(h, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None,
                              temb=temb)
                    continue
                use = b in blocks and k in steps
                enc, im_, va = (encP, imP, vaP) if use else (encA_, imA_, vaA_)
                m = (~im_ & va) if b % (2 * dit.attend_text_every_n_blocks) == 0 else (im_ & va)
                h = block(h, attention_mask=None, encoder_hidden_states=enc, encoder_attention_mask=m, temb=temb)
            shift, scale = dit.proj_out_1(F.silu(temb)).chunk(2, dim=1)
            h = dit.norm_out(h) * (1 + scale[:, None]) + shift[:, None]
            v = ah.action_decoder(dit.proj_out_2(h), emb)[:, -ah.action_horizon:].float()
            x_t = x_t + v / nst
        return BatchFeature(data={"action_pred": x_t})

    gm.get_action = get_action
