"""Policy adapters for the model-agnostic KV-masking guidance engine (core.GuideEngine).

Each adapter (1) labels the context columns every attention site of the action generator reads, (2) records the
action rows' attention mass and value norms per column during the unmasked pass, (3) removes chosen columns during
a masked pass and (4) routes each denoising step through GuideEngine.step. Only the action generator is re-run per
step; the vision-language context (KV cache / backbone features) is computed once per chunk, as in the model.

  groot      GR00T N1.7: AlternateVLDiT, 32 blocks; the 16 even blocks cross-attend to the Qwen3-VL features
             (blocks idx % 4 == 0 read the non-image tokens, idx % 4 == 2 the image tokens). Sites = even block
             indices; regions: text sites {"text"}, image sites {"cam1", "cam2", ...} (contiguous image-token runs).
  molmoact2  MolmoAct2: one ActionExpertBlock per LLM layer, each cross-attending to that layer's re-projected KV.
             Sites = block indices; regions {"cam1", ...} (image-patch tokens grouped by image), "text" (the rest).
  smolvla    SmolVLA: π0-style expert sharing SmolVLM layers (self-attention layers read prefix + suffix KV,
             cross-attention layers the re-projected prefix KV). Sites = layers that have an expert layer;
             regions {"cam1", ...}, "text" (language tokens), "state" (the state token).
π0 / π0.5 keep their own implementation (kvmask/guide_hooks.py, regions cam1 · cam2 · instr · textrest ...).
"""

from __future__ import annotations

from typing import Any

import torch

from .core import GuideEngine, attention_mass, bool_to_additive, runs


def _cam_regions(img: torch.Tensor, valid: torch.Tensor, groups: list[list[tuple[int, int]]] | None = None
                 ) -> dict[str, torch.Tensor]:
    """cam1, cam2, ... from contiguous image-token runs (or given per-sample run groups), per sample."""
    B, P = img.shape
    out: dict[str, torch.Tensor] = {}
    for b in range(B):
        g = groups[b] if groups is not None else [[r] for r in runs(img[b])]
        for ci, rr in enumerate(g):
            name = f"cam{ci + 1}"
            if name not in out:
                out[name] = torch.zeros(B, P, dtype=torch.bool, device=img.device)
            for s, e in rr:
                out[name][b, s:e] = True
    return {k: v & valid for k, v in out.items()}


# ---------------------------------------------------------------------------------------------------- GR00T N1.7
def attach_groot(policy: Any, spec: dict[str, Any]) -> GuideEngine:
    from lerobot.policies.groot import groot_n1_7 as g17

    head = policy._groot_model.action_head
    dit = head.model
    blocks = dit.transformer_blocks
    every = int(getattr(dit, "attend_text_every_n_blocks", 2))
    text_sites = [i for i in range(len(blocks)) if i % 2 == 0 and i % (2 * every) == 0]
    sites = [i for i in range(len(blocks)) if i % 2 == 0]
    eng = GuideEngine(spec, sites, dims=int(spec.get("dims", 6)))
    horizon = int(head.action_horizon)
    st: dict[str, Any] = {"zero": {}}

    def dit_pre(m: Any, args: tuple, kwargs: dict) -> Any:
        img = kwargs["image_mask"].bool()
        valid = kwargs["backbone_attention_mask"].bool()
        key = (img.data_ptr(), valid.data_ptr(), img.shape)
        if st.get("key") != key:
            st["key"] = key
            cams = _cam_regions(img, valid)
            eng.set_regions({s: ({"text": (~img) & valid} if s in text_sites else cams) for s in sites})
        if eng.mode == "ctx":
            kwargs["encoder_hidden_states"] = st["alt"][eng.ctx]
            return args, kwargs
        return None

    ctx_names = {t["ctx"] for t in eng.terms if "ctx" in t}
    assert ctx_names <= {"img_no_text"}, ctx_names
    orig_pbo = head.process_backbone_output

    def pbo(backbone_output: Any) -> Any:
        """Also build the alternative contexts: vl self-attention with image rows blocked from text columns."""
        if ctx_names:
            img = backbone_output["image_mask"].bool()
            valid = backbone_output["backbone_attention_mask"].bool()
            x = head.vlln(backbone_output["backbone_features"])
            blk = img[:, :, None] & ((~img) & valid)[:, None, :]  # (B, S, S): image row → text column
            add = bool_to_additive(~blk, x.dtype)
            for b in getattr(head.vl_self_attention, "transformer_blocks", []):
                x = b(x, attention_mask=add)
            st["alt"] = {"img_no_text": x}
        return orig_pbo(backbone_output)

    head.process_backbone_output = pbo

    def block_pre(site: int) -> Any:
        def hook(m: Any, args: tuple, kwargs: dict) -> Any:
            if eng.mode == "record":
                hs = args[0] if args else kwargs["hidden_states"]
                enc = kwargs["encoder_hidden_states"]
                attn = m.attn1
                nh = m.norm1(hs, kwargs["temb"]) if m.norm_type == "ada_norm" else m.norm1(hs)
                if m.pos_embed is not None:
                    nh = m.pos_embed(nh)
                B, H = hs.shape[0], attn.heads
                q = attn.to_q(nh).view(B, -1, H, attn.to_q.out_features // H).transpose(1, 2)
                k = attn.to_k(enc).view(B, -1, H, attn.to_k.out_features // H).transpose(1, 2)
                v = attn.to_v(enc).view(B, -1, H, attn.to_v.out_features // H)
                if getattr(attn, "norm_q", None) is not None:
                    q = attn.norm_q(q)
                if getattr(attn, "norm_k", None) is not None:
                    k = attn.norm_k(k)
                keep = kwargs["encoder_attention_mask"].bool()
                mass = attention_mass(q, k, attn.scale, bool_to_additive(keep)[:, None, None, :],
                                      rows=slice(-horizon, None))
                eng.record(site, mass, v.float().norm(dim=-1).mean(-1))
                return None
            cols = eng.cols(site)
            if cols is None:
                st["zero"].pop(site, None)
                return None
            keep = kwargs["encoder_attention_mask"].bool()
            new = keep & ~cols
            empty = ~new.any(-1)  # every column of this site removed: zero the block's attention output instead
            if bool(empty.any()):
                new = torch.where(empty[:, None], keep, new)
                st["zero"][site] = (~empty).to(hs_dtype(args, kwargs))[:, None, None]
            else:
                st["zero"].pop(site, None)
            kwargs["encoder_attention_mask"] = new
            return args, kwargs

        return hook

    def attn_post(site: int) -> Any:
        def hook(m: Any, args: tuple, out: Any) -> Any:
            z = st["zero"].get(site) if eng.mode == "mask" else None
            return out if z is None else out * z

        return hook

    handles = [dit.register_forward_pre_hook(dit_pre, with_kwargs=True)]
    for s in sites:
        handles.append(blocks[s].register_forward_pre_hook(block_pre(s), with_kwargs=True))
        handles.append(blocks[s].attn1.register_forward_hook(attn_post(s)))
    orig_ei = g17.euler_integrate

    def ei(denoise_fn: Any, noise: Any, *a: Any, **kw: Any) -> Any:
        eng.begin_sample()
        return orig_ei(lambda *x, **y: eng.step(denoise_fn, *x, **y), noise, *a, **kw)

    g17.euler_integrate = ei

    def detach() -> None:
        for h in handles:
            h.remove()
        g17.euler_integrate = orig_ei
        del head.process_backbone_output

    eng.detach = detach  # type: ignore[attr-defined]
    return eng


def hs_dtype(args: tuple, kwargs: dict) -> torch.dtype:
    hs = args[0] if args else kwargs.get("hidden_states")
    return hs.dtype if hs is not None else torch.float32


# ---------------------------------------------------------------------------------------------------- MolmoAct2
def attach_molmoact2(policy: Any, spec: dict[str, Any]) -> GuideEngine:
    bb = policy._backbone()
    expert = bb._require_action_expert()
    cfg = bb.config
    blocks = expert.blocks
    sites = list(range(len(blocks)))
    eng = GuideEngine(spec, sites, dims=int(spec.get("dims", 6)))
    st: dict[str, Any] = {"zero": {}}

    def regions(input_ids: torch.Tensor, valid: torch.Tensor, n_images: int | None) -> None:
        patch = input_ids == cfg.image_patch_id
        end = input_ids == cfg.image_end_token_id
        groups = []
        for b in range(input_ids.shape[0]):
            rr = runs(patch[b])
            n_end = int(end[b].sum())
            per = max(1, n_end // n_images) if n_images and n_end >= n_images else 1
            ends = end[b].nonzero().flatten().tolist()
            g: dict[int, list] = {}
            for s, e in rr:
                img_i = sum(1 for p in ends if p < s) // per  # image index = end tokens seen before the run
                g.setdefault(img_i, []).append((s, e))
            groups.append([g[i] for i in sorted(g)])
        cams = _cam_regions(patch, valid, groups)
        text = valid & ~patch
        for c in cams.values():
            text &= ~c
        regs = {**cams, "text": text}
        eng.set_regions(dict.fromkeys(sites, regs))

    orig_gen = bb.generate_actions_from_inputs

    def gen(*a: Any, **kw: Any) -> Any:
        ids = kw.get("input_ids", a[0] if a else None)
        am = kw.get("encoder_attention_mask")
        if am is None:
            am = bb._get_encoder_attention_mask(ids, kw.get("attention_mask"))
        grids = kw.get("image_grids")
        n_img = int(grids.shape[0] // ids.shape[0]) if grids is not None and grids.shape[0] else None
        regions(ids, am.bool(), n_img)
        eng.begin_sample()
        mgr = bb.action_cuda_graph_manager
        bb.action_cuda_graph_manager = None  # the guided loop re-enters the expert: no CUDA-graph replay
        try:
            return orig_gen(*a, **kw)
        finally:
            bb.action_cuda_graph_manager = mgr

    orig_fwc = expert.forward_with_context

    def fwc(*a: Any, **kw: Any) -> Any:
        return eng.step(orig_fwc, *a, **kw)

    def cross_pre(site: int) -> Any:
        def hook(m: Any, args: tuple, kwargs: dict) -> Any:
            am = kwargs.get("attn_mask")
            if eng.mode == "record":
                x = args[0]
                B, T, _ = x.shape
                q = m.q_proj(x).view(B, T, m.num_heads, m.head_dim).transpose(1, 2)
                if m.q_norm is not None:
                    q = m.q_norm(q)
                k = m._as_heads(kwargs["kv_k"]).transpose(1, 2)
                v = m._as_heads(kwargs["kv_v"])
                eng.record(site, attention_mass(q, k, m.head_dim**-0.5, am), v.float().norm(dim=-1).mean(-1))
                return None
            cols = eng.cols(site)
            if cols is None:
                return None
            P = cols.shape[-1]
            base = am if am is not None else torch.zeros(cols.shape[0], 1, 1, P, dtype=args[0].dtype,
                                                         device=cols.device)
            drop = bool_to_additive(~cols, base.dtype)[:, None, None, :]
            st["zero"][site] = None
            if am is not None:
                keep = am[:, 0, 0, :] > torch.finfo(am.dtype).min / 2
                empty = ~(keep & ~cols).any(-1)
                if bool(empty.any()):
                    drop = torch.where(empty[:, None, None, None], torch.zeros_like(drop), drop)
                    st["zero"][site] = (~empty).to(args[0].dtype)[:, None, None]
            kwargs["attn_mask"] = (base + drop).clamp(min=torch.finfo(base.dtype).min)
            return args, kwargs

        return hook

    def cross_post(site: int) -> Any:
        def hook(m: Any, args: tuple, out: Any) -> Any:
            z = st["zero"].get(site) if eng.mode == "mask" else None
            return out if z is None else out * z

        return hook

    handles = []
    for s in sites:
        handles.append(blocks[s].cross_attn.register_forward_pre_hook(cross_pre(s), with_kwargs=True))
        handles.append(blocks[s].cross_attn.register_forward_hook(cross_post(s)))
    bb.generate_actions_from_inputs = gen
    expert.forward_with_context = fwc

    def detach() -> None:
        for h in handles:
            h.remove()
        del bb.generate_actions_from_inputs, expert.forward_with_context

    eng.detach = detach  # type: ignore[attr-defined]
    return eng


# ---------------------------------------------------------------------------------------------------- SmolVLA
def attach_smolvla(policy: Any, spec: dict[str, Any]) -> GuideEngine:
    from lerobot.policies.smolvla import modeling_smolvla as ms

    model = policy.model
    vwe = model.vlm_with_expert
    layers = vwe.get_model_layers([vwe.get_vlm_model().text_model, vwe.lm_expert])
    sites = [i for i, e in enumerate(layers[1]) if e is not None]
    eng = GuideEngine(spec, sites, dims=int(spec.get("dims", 6)))
    st: dict[str, Any] = {"L": None, "den": False, "P": None, "n_img": []}
    special = bool(getattr(model, "add_image_special_tokens", False))

    orig_embed_image = vwe.embed_image

    def embed_image(img: Any) -> Any:
        out = orig_embed_image(img)
        st["n_img"].append(out.shape[1])
        return out

    orig_prefix = model.embed_prefix

    def embed_prefix(images: Any, img_masks: Any, lang_tokens: Any, lang_masks: Any, *a: Any, **kw: Any) -> Any:
        st["n_img"] = []
        out = orig_prefix(images, img_masks, lang_tokens, lang_masks, *a, **kw)
        pad = out[1].bool()
        B, P = pad.shape
        regs: dict[str, torch.Tensor] = {}
        pos = 0
        for ci, n in enumerate(st["n_img"]):
            pos += int(special)
            r = torch.zeros(B, P, dtype=torch.bool, device=pad.device)
            r[:, pos:pos + n] = True
            regs[f"cam{ci + 1}"] = r & pad
            pos += n + int(special)
        L = lang_tokens.shape[1]
        text = torch.zeros(B, P, dtype=torch.bool, device=pad.device)
        text[:, pos:pos + L] = lang_masks.bool()
        regs["text"] = text & pad
        state = torch.zeros(B, P, dtype=torch.bool, device=pad.device)
        state[:, pos + L:pos + L + 1] = True
        regs["state"] = state & pad
        st["P"] = P
        eng.set_regions(dict.fromkeys(sites, regs))
        return out

    def wrap_layer(fn: Any) -> Any:
        def wrapped(model_layers: Any, inputs_embeds: Any, layer_idx: int, position_ids: Any, attention_mask: Any,
                    *a: Any, **kw: Any) -> Any:
            st["den"] = inputs_embeds[0] is None
            st["L"] = layer_idx
            cols = eng.cols(layer_idx) if st["den"] else None
            if cols is not None:
                attention_mask = attention_mask.clone()
                P = cols.shape[-1]
                attention_mask[:, :, :P] &= ~cols[:, None, :]
            try:
                return fn(model_layers, inputs_embeds, layer_idx, position_ids, attention_mask, *a, **kw)
            finally:
                st["L"] = None

        return wrapped

    orig_eager = vwe.eager_attention_forward

    def eager(attention_mask: Any, batch_size: int, head_dim: int, q: Any, k: Any, v: Any) -> Any:
        L = st["L"]
        if eng.mode == "record" and st["den"] and L in sites:
            P = st["P"]
            qh = q.transpose(1, 2)  # (B, H, Q, d)
            kh = k.transpose(1, 2)
            add = bool_to_additive(attention_mask[:, None, :, :])
            mass = attention_mass(qh, kh, head_dim**-0.5, add)[:, :P]
            eng.record(L, mass, v[:, :P].float().norm(dim=-1).mean(-1))
        return orig_eager(attention_mask, batch_size, head_dim, q, k, v)

    orig_attn, orig_cross = vwe.forward_attn_layer, vwe.forward_cross_attn_layer
    vwe.forward_attn_layer = wrap_layer(orig_attn)
    vwe.forward_cross_attn_layer = wrap_layer(orig_cross)
    vwe.eager_attention_forward = eager
    vwe.embed_image = embed_image
    model.embed_prefix = embed_prefix
    orig_ei = ms.euler_integrate

    def ei(denoise_fn: Any, noise: Any, *a: Any, **kw: Any) -> Any:
        eng.begin_sample()
        return orig_ei(lambda *x, **y: eng.step(denoise_fn, *x, **y), noise, *a, **kw)

    ms.euler_integrate = ei

    def detach() -> None:
        del vwe.forward_attn_layer, vwe.forward_cross_attn_layer, vwe.eager_attention_forward, vwe.embed_image
        del model.embed_prefix
        ms.euler_integrate = orig_ei

    eng.detach = detach  # type: ignore[attr-defined]
    return eng


ADAPTERS = {"groot": attach_groot, "molmoact2": attach_molmoact2, "smolvla": attach_smolvla}
