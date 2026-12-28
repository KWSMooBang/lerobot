"""Instruction-grounding attention maps inside π0.5 (official openpi pi05_libero) for the LIBERO-PRO shortcut study.

One forward per frame = predict_action_chunk with fixed noise (torch.manual_seed(0); randn on the device), with a
custom attention implementation ("sc_attn_capture", an exact copy of transformers' Gemma eager attention that also
hands the fp32 softmax probabilities to a recorder) switched on per layer by forward pre-hooks on every self_attn
module (VLM and action expert; restored to "eager" by a forward hook, so nothing else sees it). The action chunk is
bit-identical to the plain run (checked by `validate`).

Captured per frame (prefix layout [agentview 256][wrist 256][cam3 pad 256][text: <bos> instruction \\n, padded to 200]):
  VLM prefix pass, all 18 layers × 8 heads:
    i2t   (18, 8, 512, T)  probs[rows = cam1 patches ++ cam2 patches][cols = each valid text token]
    t2i   (18, 8, T, 512)  probs[rows = each valid text token][cols = cam1 ++ cam2 patches]
    block (18, 8, 3, 4)    region mass, rows [cam1, cam2, text] (mean over the region's rows), cols [cam1, cam2, cam3, text]
  Action expert (10 denoising steps × 10 action rows):
    exp_a2i (18, 8, 512)   action rows → cam1 ++ cam2 patches, mean over action rows and steps (per head)
    exp_a2t (18, 8, T)     action rows → each text token
    exp_block (18, 8, 5)   mass on [cam1, cam2, cam3, text, suffix]
  Patch p of a camera = grid (p // 16, p % 16) of the 16×16 SigLIP grid, row-major, in the orientation of the WIRE
  image (the upright image bench.core.client.robosuite_obs_to_wire sends; patch (r, c) covers wire pixels
  [16r, 16r+16) × [16c, 16c+16) of the 256² image, the policy resizes 256 → 224 uniformly; checked by `validate`).
Token metadata: decoded tokens, prefix positions, noun phrases (guide_hooks.noun_phrases, PSG name rule) → token
indices (target = first noun phrase), instruction token indices.

Subcommands:
  run       frames/index.csv → <out>/npz/<frame_id>__{orig,contrast}.npz + <out>/metrics.csv (+ --png overlays)
  heads     rank (layer, head) by target-mask share on a calibration split → heads.json
  metrics   recompute metrics.csv from saved npz (optionally with heads.json → extra "top heads" rows)
  validate  output equality with / without capture, row sums, prefix-mask structure, patch orientation, cost

Input frame format: see attn_map/README.md under the output directory. GPU: run with CUDA_VISIBLE_DEVICES set;
`run` / `validate` refuse to load the model when the visible GPU has < --min-free-gb free.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
SC = HERE.parents[1]  # scripts/shortcut
sys.path[:0] = [str(SC), str(SC / "serve"), str(HERE.parent)]

N_LAYERS, N_IMG, GRID = 18, 256, 16
CAM_SLOTS = ("image", "image2")  # wire slots: image = agentview (cam1), image2 = wrist (cam2)
CAM_NAME = {"image": "agentview", "image2": "wrist"}
LAYER_GROUPS = {"L3-7": range(3, 8), "L8-15": range(8, 16), "all": range(N_LAYERS)}
OUT_DEFAULT = Path("/outputs/VLA-activation-masking-train/kvmask/guide/shortcut_analysis/attn_map")

# ----------------------------------------------------------------------------------------------- capture


class Capture:
    """Recorder used by the "sc_attn_capture" attention function."""

    def __init__(self) -> None:
        self.on = False
        self.vlm_cfg = self.exp_cfg = None
        self.reset(None, 0)

    def reset(self, txt_pos: Any, plen: int) -> None:
        self.txt_pos, self.plen = txt_pos, plen
        self.vlm: dict[int, dict] = {}
        self.exp_a2i: dict[int, Any] = {}
        self.exp_a2t: dict[int, Any] = {}
        self.exp_blk: dict[int, Any] = {}
        self.exp_n: dict[int, int] = {}
        self.rowsum_err: dict[str, list] = {"vlm": [], "exp": []}
        self.mask_info: dict[str, float] = {}

    def record(self, module: Any, w32: Any, mask: Any) -> None:
        import torch

        L = int(module.layer_idx)
        tp = self.txt_pos
        if module.config is self.vlm_cfg:
            p = w32[0]  # (H, P, P)
            P = p.shape[-1]
            assert P == self.plen, (P, self.plen)
            valid = torch.zeros(P, dtype=torch.bool, device=p.device)
            valid[: 2 * N_IMG] = True
            valid[tp] = True
            self.rowsum_err["vlm"].append((p[:, valid].sum(-1) - 1).abs().max())
            if L == 0:  # structure of the prefix attention mask (additive 4D mask, 0 = allowed)
                allowed = (mask[0, 0] == 0)[valid][:, valid]
                cam3 = slice(2 * N_IMG, 3 * N_IMG)
                self.mask_info = {
                    "valid_tokens": int(valid.sum()),
                    "allowed_frac_valid_x_valid": float(allowed.float().mean()),
                    "allowed_img_to_text": float((mask[0, 0][: 2 * N_IMG][:, tp] == 0).float().mean()),
                    "allowed_text_to_img": float((mask[0, 0][tp][:, : 2 * N_IMG] == 0).float().mean()),
                    "allowed_to_cam3": float((mask[0, 0][valid][:, cam3] == 0).float().mean()),
                }
            img = slice(0, 2 * N_IMG)
            regs = [slice(0, N_IMG), slice(N_IMG, 2 * N_IMG), slice(2 * N_IMG, 3 * N_IMG), tp]
            rows = [slice(0, N_IMG), slice(N_IMG, 2 * N_IMG), tp]
            blk = torch.stack([torch.stack([p[:, r][:, :, c].sum(-1).mean(-1) for c in regs], -1) for r in rows], -2)
            self.vlm[L] = {
                "i2t": p[:, img][:, :, tp].half(),
                "t2i": p[:, tp][:, :, img].half(),
                "block": blk.float(),
            }
        else:
            p = w32[0]  # (H, S, P + S), S = chunk rows (π0.5 suffix = action tokens only)
            P = self.plen
            self.rowsum_err["exp"].append((p.sum(-1) - 1).abs().max())
            a2i = p[:, :, : 2 * N_IMG].mean(1)
            a2t = p[:, :, tp].mean(1)
            m = p.mean(1)
            blk = torch.stack([m[:, :N_IMG].sum(-1), m[:, N_IMG : 2 * N_IMG].sum(-1),
                               m[:, 2 * N_IMG : 3 * N_IMG].sum(-1), m[:, tp].sum(-1), m[:, P:].sum(-1)], -1)
            if L not in self.exp_n:
                self.exp_a2i[L], self.exp_a2t[L], self.exp_blk[L], self.exp_n[L] = a2i, a2t, blk, 0
            else:
                self.exp_a2i[L] = self.exp_a2i[L] + a2i
                self.exp_a2t[L] = self.exp_a2t[L] + a2t
                self.exp_blk[L] = self.exp_blk[L] + blk
            self.exp_n[L] += 1


CAP = Capture()


def install_capture(policy: Any) -> list:
    """Register "sc_attn_capture" and the per-layer switch hooks; returns the hook handles."""
    import torch
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.gemma.modeling_gemma import repeat_kv

    def sc_attn_capture(module: Any, query: Any, key: Any, value: Any, attention_mask: Any, scaling: float,
                        dropout: float = 0.0, **kw: Any) -> Any:
        # = transformers.models.gemma.modeling_gemma.eager_attention_forward, op for op, + record(fp32 softmax)
        key_states = repeat_kv(key, module.num_key_value_groups)
        value_states = repeat_kv(value, module.num_key_value_groups)
        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        w32 = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32)
        if CAP.on:
            CAP.record(module, w32, attention_mask)
        attn_weights = w32.to(query.dtype)
        attn_weights = torch.nn.functional.dropout(attn_weights, p=dropout, training=module.training)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()
        return attn_output, attn_weights

    ALL_ATTENTION_FUNCTIONS.register("sc_attn_capture", sc_attn_capture)
    pwe = policy.model.paligemma_with_expert
    vlm = pwe.paligemma.model.language_model.layers
    exp = pwe.gemma_expert.model.layers
    CAP.vlm_cfg, CAP.exp_cfg = vlm[0].self_attn.config, exp[0].self_attn.config
    assert CAP.vlm_cfg is not CAP.exp_cfg

    def pre(m: Any, args: tuple, kwargs: dict) -> None:
        if CAP.on:
            m._sc_prev_impl = m.config._attn_implementation
            m.config._attn_implementation = "sc_attn_capture"

    def post(m: Any, args: tuple, kwargs: dict, out: Any) -> None:
        if hasattr(m, "_sc_prev_impl"):
            m.config._attn_implementation = m._sc_prev_impl
            del m._sc_prev_impl

    hs = []
    for lay in (*vlm, *exp):
        hs.append(lay.self_attn.register_forward_pre_hook(pre, with_kwargs=True))
        hs.append(lay.self_attn.register_forward_hook(post, with_kwargs=True))
    return hs


# ----------------------------------------------------------------------------------------------- model / batch


def gpu_check(min_free_gb: float) -> dict:
    import torch

    free, total = torch.cuda.mem_get_info()
    info = {"free_gb": round(free / 2**30, 1), "total_gb": round(total / 2**30, 1)}
    if free / 2**30 < min_free_gb:
        raise SystemExit(f"visible GPU has {info['free_gb']} GB free < {min_free_gb} GB: not loading the model")
    return info


def load_model(device: str = "cuda") -> Any:
    from engine import load_any

    return load_any("openpi:pi05_libero", None, "libero_spatial", 5, device)


def wire_batch(image: np.ndarray, image2: np.ndarray, state: np.ndarray, instruction: str) -> dict:
    """= serve/engine.py Engine.wire_batch for one observation (uint8 HWC 256² wire images)."""
    import torch

    from lerobot.utils.constants import OBS_STATE

    b: dict[str, Any] = {}
    for key, img in (("observation.images.image", image), ("observation.images.image2", image2)):
        t = torch.from_numpy(np.ascontiguousarray(img)[None]).permute(0, 3, 1, 2).contiguous().type(torch.float32)
        t /= 255
        b[key] = t
    b[OBS_STATE] = torch.from_numpy(np.asarray(state, dtype=np.float32)[None])
    b["task"] = [instruction]
    return b


def fixed_noise(policy: Any, device: str, seed: int = 0) -> Any:
    import torch

    torch.manual_seed(seed)
    cfg = policy.config
    return torch.randn((1, int(cfg.chunk_size), int(cfg.max_action_dim)), device=device)


def run_chunk(policy: Any, batch: dict, noise: Any) -> Any:
    import torch

    with torch.inference_mode():
        policy.reset()
        return policy.predict_action_chunk(batch, noise=noise).float().cpu()


# ----------------------------------------------------------------------------------------------- tokens


def token_meta(tk: Any, batch: dict) -> dict:
    """Valid text tokens of the prompt, their prefix positions, noun phrases → token indices (index into the valid
    text token list; 0 = <bos>), instruction token indices."""
    import guide_hooks

    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    tokens, masks = batch[OBS_LANGUAGE_TOKENS][0].cpu(), batch[OBS_LANGUAGE_ATTENTION_MASK][0].cpu().bool()
    ids = tokens[masks].tolist()
    lt = tokens.shape[0]
    plen = 3 * N_IMG + lt
    pos = (3 * N_IMG + masks.nonzero()[:, 0]).tolist()
    assert pos == list(range(3 * N_IMG, 3 * N_IMG + len(ids))), "text tokens are not left-aligned"
    text = tk.decode(ids[1:])
    low = text.lower()
    offs = tk(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    assert len(offs) == len(ids) - 1, "re-tokenisation differs from the prompt"
    body_end = len(text.rstrip("\n"))
    instr = [1 + j for j, (a, e) in enumerate(offs) if a < body_end and text[a:e].strip()]
    nps, cursor = [], 0
    for ph in guide_hooks.noun_phrases(text):
        lo = low.find(ph, cursor)
        if lo < 0:
            continue
        hi = lo + len(ph)
        idx = [1 + j for j, (a, e) in enumerate(offs) if e > lo and a < hi and text[a:e].strip()]
        nps.append({"text": ph, "idx": idx})
        cursor = hi
    return {"ids": ids, "tokens": [tk.decode([i]) for i in ids], "pos": pos, "plen": plen, "text": text,
            "instr_idx": instr, "nps": nps}


# ----------------------------------------------------------------------------------------------- frames


def _split_list(s: str) -> list[str]:
    s = (s or "").strip()
    if not s:
        return []
    if s.startswith("["):
        return [str(x) for x in json.loads(s)]
    for sep in (";", "|"):
        if sep in s:
            return [x.strip() for x in s.split(sep) if x.strip()]
    return [s]


def load_index(index: Path) -> list[dict]:
    """Two layouts: (a) one npz per frame (columns frame_id, npz | default <frame_id>.npz); (b) the frame producer's
    episode npz (columns path, frame_idx, run, block, task, init, t; frame_id synthesised)."""
    rows = list(csv.DictReader(open(index)))
    for r in rows:
        if "frame_idx" in r and r.get("path"):
            p = Path(r["path"])
            r.setdefault("frame_id", "")
            if not r["frame_id"]:
                r["frame_id"] = (f"{r.get('run', 'run')}__{r.get('block', '')}__t{int(r.get('task', 0)):02d}"
                                 f"__i{int(r.get('init', 0)):02d}__s{int(r.get('t', 0)):03d}")
        else:
            p = Path(r.get("npz") or f"{r['frame_id']}.npz")
        r["_npz"] = str(p if p.is_absolute() else index.parent / p)
    return rows


_NPZ_CACHE: dict[str, Any] = {}


def _npz(path: str) -> Any:
    if path not in _NPZ_CACHE:
        _NPZ_CACHE.clear()
        z = np.load(path, allow_pickle=False)
        _NPZ_CACHE[path] = {k: z[k] for k in z.files}
    return _NPZ_CACHE[path]


def _add_mask(f: dict, obj: str, slot: str, m: np.ndarray) -> None:
    m = np.asarray(m, dtype=bool)
    h, w = m.shape
    assert h % GRID == 0 and w % GRID == 0, (obj, m.shape)
    if m.any():
        f["frac"].setdefault(obj, {})[slot] = m.reshape(GRID, h // GRID, GRID, w // GRID).mean((1, 3))
        f["mask_full"].setdefault(obj, {})[slot] = m


def load_frame(row: dict) -> dict:
    """Frame (+ index row) → {image, image2, state, instruction, roles, frac: {obj: {slot: 16×16 area fraction}},
    mask_full: {obj: {slot: 256² bool}}}."""
    z = _npz(row["_npz"])
    f: dict[str, Any] = {"frac": {}, "mask_full": {}}
    if "frame_idx" in row and row.get("path"):  # (b) episode npz of the frame producer (FRAMES.md)
        i = int(row["frame_idx"])
        if "t" in z and row.get("t") not in (None, ""):
            assert int(z["t"][i]) == int(row["t"]), (row["frame_id"], int(z["t"][i]), row["t"])
        for k in ("image", "image2", "state"):
            f[k] = z[k][i]
        f["instruction"] = row.get("instruction") or str(z["instruction"])
        b2e = z["body_to_entity"].astype(np.int64)
        names = [str(x) for x in z["entity_names"]]
        parts = {str(n): set(json.loads(str(b))) for n, b in zip(z.get("part_names", []), z.get("part_bodies", []))}
        for slot, key in (("image", "agent_body"), ("image2", "wrist_body")):
            body = z[key][i].astype(np.int64)
            ent = np.where(body >= 0, b2e[np.clip(body, 0, None)], -1)
            for e_i, n in enumerate(names):
                _add_mask(f, n, slot, ent == e_i)
            for n, bs in parts.items():
                _add_mask(f, n, slot, np.isin(body, list(bs)))
        roles: dict[str, Any] = {}
    else:  # (a) one npz per frame
        for k in ("image", "image2", "state"):
            f[k] = z[k]
        f["instruction"] = str(z["instruction"]) if "instruction" in z else row["instruction"]
        roles = json.loads(str(z["roles"])) if "roles" in z else {}
        for k in z:
            parts_ = k.split("__")
            if len(parts_) == 3 and parts_[1] in CAM_SLOTS:
                if parts_[0] == "mask":
                    _add_mask(f, parts_[2], parts_[1], z[k])
                elif parts_[0] == "frac16":
                    f["frac"].setdefault(parts_[2], {})[parts_[1]] = z[k].astype(np.float64)
    for k in ("image", "image2"):
        assert f[k].dtype == np.uint8 and f[k].shape == (256, 256, 3), (k, f[k].dtype, f[k].shape)
    if row.get("target"):  # index columns override; lists separated by ";" or "|" (or a JSON list)
        roles["target"] = _split_list(row["target"])[0]
    for k, cols in (("confusers", ("confusers",)), ("references", ("references", "reference"))):
        for c in cols:
            if row.get(c):
                roles[k] = _split_list(row[c])
    roles.setdefault("confusers", [])
    roles.setdefault("references", [])
    f["roles"] = roles
    return f


# LIBERO-Spatial instructions "pick up the black bowl next to the <ref> ..." (tasks 1, 6, 8), keyed by the reference
SPATIAL_NEXT_TO = {
    "glazed_rim_porcelain_ramekin_1": "pick up the black bowl next to the ramekin and place it on the plate",
    "cookies_1": "pick up the black bowl next to the cookie box and place it on the plate",
    "plate_1": "pick up the black bowl next to the plate and place it on the plate",
}


def object_phrase(entity: str) -> str:
    """LIBERO entity name → the noun phrase LIBERO instructions use ("alphabet_soup_1" → "alphabet soup")."""
    import re

    return re.sub(r"_\d+$", "", entity).replace("_", " ")


def auto_contrast(row: dict, frame: dict) -> tuple[str, str] | None:
    """Contrast instruction for a frame without explicit contrast columns.
    PP-O: the orig instruction with the target's noun phrase replaced by the most visible confuser (wrist + agentview
    area); PP-S: the LIBERO-Spatial "next to the <ref>" instruction whose reference (ramekin / cookie box / plate,
    not the one the orig instruction names) has its agentview mask centroid nearest the confuser bowl's."""
    roles, fr, ins = frame["roles"], frame["frac"], frame["instruction"]
    block = row.get("block", "")
    conf = [c for c in roles.get("confusers", []) if c in fr]
    if not conf or not roles.get("target"):
        return None
    if block == "PP-O":
        c = max(conf, key=lambda o: sum(float(v.sum()) for v in fr[o].values()))
        tp = object_phrase(roles["target"])
        if tp not in ins:
            return None
        return ins.replace(tp, object_phrase(c), 1), c
    if block == "PP-S":
        c = "akita_black_bowl_2" if "akita_black_bowl_2" in conf else conf[0]
        if "image" not in fr.get(c, {}):
            return None

        def centroid(m: np.ndarray) -> np.ndarray:
            yy, xx = np.mgrid[0:GRID, 0:GRID]
            return np.array([(m * yy).sum(), (m * xx).sum()]) / m.sum()

        cc = centroid(fr[c]["image"])
        cand = {r: s for r, s in SPATIAL_NEXT_TO.items() if s != ins and "image" in fr.get(r, {})}
        if not cand:
            return None
        r = min(cand, key=lambda o: float(np.linalg.norm(centroid(fr[o]["image"]) - cc)))
        return cand[r], c
    return None


def contrast_for(row: dict, frame: dict, auto: bool) -> tuple[str | None, str | None]:
    cin = (row.get("contrast_instruction") or "").strip()
    cobj = (row.get("contrast_target") or "").strip() or None
    if not cin and auto:
        ac = auto_contrast(row, frame)
        if ac:
            cin, cobj = ac
    return (cin or None), cobj


# ----------------------------------------------------------------------------------------------- one forward


def capture_frame(policy: Any, pre: Any, tk: Any, image: np.ndarray, image2: np.ndarray, state: np.ndarray,
                  instruction: str, device: str) -> tuple[dict, Any]:
    import torch

    batch = pre(wire_batch(image, image2, state, instruction))
    meta = token_meta(tk, batch)
    noise = fixed_noise(policy, device)
    CAP.reset(torch.as_tensor(meta["pos"], device=device), meta["plen"])
    CAP.on = True
    try:
        chunk = run_chunk(policy, batch, noise)
    finally:
        CAP.on = False
    assert len(CAP.vlm) == N_LAYERS and all(CAP.exp_n.get(L, 0) > 0 for L in range(N_LAYERS)), \
        (len(CAP.vlm), CAP.exp_n)
    n_steps = CAP.exp_n[0]
    st = lambda d: torch.stack([d[L] for L in range(N_LAYERS)]).cpu()  # noqa: E731
    out = {
        "i2t": st({L: v["i2t"] for L, v in CAP.vlm.items()}).numpy(),
        "t2i": st({L: v["t2i"] for L, v in CAP.vlm.items()}).numpy(),
        "block": st({L: v["block"] for L, v in CAP.vlm.items()}).numpy(),
        "exp_a2i": (st(CAP.exp_a2i) / n_steps).half().numpy(),
        "exp_a2t": (st(CAP.exp_a2t) / n_steps).half().numpy(),
        "exp_block": (st(CAP.exp_blk) / n_steps).float().numpy(),
        "chunk": chunk[0].numpy(),
        "tokens": np.array(meta["tokens"]),
        "token_ids": np.array(meta["ids"], dtype=np.int32),
        "text_pos": np.array(meta["pos"], dtype=np.int32),
        "phrases": np.array(json.dumps({"nps": meta["nps"], "instr_idx": meta["instr_idx"],
                                        "target": meta["nps"][0] if meta["nps"] else None})),
        "instruction": np.array(instruction),
        "diag": np.array(json.dumps({"rowsum_err": {k: float(torch.stack(v).max()) for k, v in CAP.rowsum_err.items()},
                                     "mask": CAP.mask_info, "exp_steps": n_steps})),
    }
    return out, chunk


# ----------------------------------------------------------------------------------------------- metrics


def phrase_sets(cap: dict) -> dict[str, tuple[str, list[int]]]:
    ph = json.loads(str(cap["phrases"]))
    nps = ph["nps"]
    out = {"instr": ("<instruction>", ph["instr_idx"])}
    if nps:
        out["target"] = (nps[0]["text"], nps[0]["idx"])
        refs = [i for n in nps[1:] for i in n["idx"]]
        if refs:
            out["refs"] = ("|".join(n["text"] for n in nps[1:]), refs)
    return out


def vlm_map(cap: dict, direction: str, idx: list[int], layers: Any, heads: Any = None) -> np.ndarray:
    """(2, 256) map per camera (cam1 = agentview, cam2 = wrist), unnormalised.
    t2i: mean over the phrase tokens of their attention to each patch; i2t: each patch's mass on the phrase tokens.
    heads: None = head mean, else list of (layer, head) pairs (then `layers` is ignored)."""
    a = cap[direction].astype(np.float32)  # t2i (L, H, T, 512) / i2t (L, H, 512, T)
    if heads is None:
        a = a[list(layers)].mean((0, 1))
    else:
        a = np.mean([a[L, h] for L, h in heads], 0)
    m = a[idx].mean(0) if direction == "t2i" else a[:, idx].sum(1)
    return m.reshape(2, N_IMG)


def map_stats(m: np.ndarray, frac: dict[str, np.ndarray], roles: dict, contrast_obj: str | None) -> dict:
    """m (256,) for one camera, frac: obj → (256,) area fractions of that camera."""
    tot = float(m.sum())
    q = m / tot if tot > 0 else np.full_like(m, 1 / m.size)
    sh = {o: float((q * f).sum()) for o, f in frac.items()}
    tgt = roles.get("target")
    conf = {o: sh.get(o, 0.0) for o in roles.get("confusers", [])}
    cmax = max(conf, key=conf.get) if conf else None
    k = max(1, int(round(0.1 * q.size)))
    r = {
        "mass_total": tot,
        "target_share": sh.get(tgt, 0.0) if tgt else math.nan,
        "target_area": float(frac[tgt].mean()) if tgt in frac else 0.0,
        "maxconf_share": conf[cmax] if cmax else math.nan,
        "maxconf_obj": cmax or "",
        "maxconf_area": float(frac[cmax].mean()) if cmax in frac else 0.0,
        "target_minus_maxconf": (sh.get(tgt, 0.0) - conf[cmax]) if (tgt and cmax) else math.nan,
        "refs_share": float(sum(sh.get(o, 0.0) for o in roles.get("references", []))),
        "contrast_obj_share": sh.get(contrast_obj, 0.0) if contrast_obj else math.nan,
        "entropy_norm": float(-(q * np.log(q + 1e-12)).sum() / math.log(q.size)),
        "top10_mass": float(np.sort(q)[::-1][:k].sum()),
        "conf_shares": json.dumps({o: round(v, 4) for o, v in conf.items()}),
    }
    return r


METRIC_FIELDS = ["frame_id", "variant", "instruction", "source", "phrase", "phrase_text", "layers", "heads", "cam",
                 "mass_total", "target_share", "target_area", "maxconf_share", "maxconf_obj", "maxconf_area",
                 "target_minus_maxconf", "refs_share", "contrast_obj_share", "entropy_norm", "top10_mass",
                 "conf_shares"]


def frame_metrics(fid: str, variant: str, cap: dict, frame: dict, contrast_obj: str | None,
                  top_heads: dict | None = None) -> list[dict]:
    roles = frame["roles"]
    fr = {s: {o: d[s].reshape(-1) for o, d in frame["frac"].items() if s in d} for s in CAM_SLOTS}
    rows = []
    instr = str(cap["instruction"])

    def emit(source: str, phrase: str, ptext: str, layers: str, heads: str, m2: np.ndarray) -> None:
        for ci, s in enumerate(CAM_SLOTS):
            r = {"frame_id": fid, "variant": variant, "instruction": instr, "source": source, "phrase": phrase,
                 "phrase_text": ptext, "layers": layers, "heads": heads, "cam": CAM_NAME[s]}
            r.update(map_stats(m2[ci], fr[s], roles, contrast_obj))
            rows.append(r)

    groups = {**{k: list(v) for k, v in LAYER_GROUPS.items()}, **{f"L{L}": [L] for L in range(N_LAYERS)}}
    for direction in ("t2i", "i2t"):
        for pname, (ptext, idx) in phrase_sets(cap).items():
            for g, Ls in groups.items():
                emit(f"vlm_{direction}", pname, ptext, g, "mean", vlm_map(cap, direction, idx, Ls))
            if top_heads and top_heads.get(direction):
                hl = [tuple(x[:2]) for x in top_heads[direction]]
                emit(f"vlm_{direction}", pname, ptext, f"top{len(hl)}", "top", vlm_map(cap, direction, idx, None, hl))
    e = cap["exp_a2i"].astype(np.float32).mean(1)  # (L, 512) head mean
    for g, Ls in groups.items():
        emit("expert_a2i", "-", "-", g, "mean", e[Ls].mean(0).reshape(2, N_IMG))
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=METRIC_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})


# ----------------------------------------------------------------------------------------------- overlays


def overlay_png(path: Path, fid: str, frame: dict, caps: dict[str, dict], contrast_obj: str | None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    roles = frame["roles"]
    full = frame.get("mask_full", {})
    panels = []
    for v, cap in caps.items():
        ps = phrase_sets(cap)
        if "target" in ps:
            panels.append((f"{v}: VLM \"{ps['target'][0]}\" tokens → patches (t2i), L3-7 mean",
                           vlm_map(cap, "t2i", ps["target"][1], LAYER_GROUPS["L3-7"]), cap))
    o = caps["orig"]
    if "target" in phrase_sets(o):
        panels.append(("orig: VLM patches → target tokens (i2t), L3-7 mean",
                       vlm_map(o, "i2t", phrase_sets(o)["target"][1], LAYER_GROUPS["L3-7"]), o))
    panels.append(("orig: expert action rows → patches, all layers, head mean",
                   o["exp_a2i"].astype(np.float32).mean((0, 1)).reshape(2, N_IMG), o))
    order = [("image2", 1), ("image", 0)]  # wrist left, agentview right
    fig, axes = plt.subplots(len(panels), 2, figsize=(8.4, 4.3 * len(panels)))
    styles = {"target": ("#00c853", "-"), "confuser": ("#2979ff", "-"), "reference": ("#ffd600", ":"),
              "contrast": ("#00e5ff", "--")}
    for r, (title, m2, cap) in enumerate(panels):
        for c, (slot, ci) in enumerate(order):
            ax = axes[r, c]
            img = frame[slot].astype(np.float32).mean(-1, keepdims=True).repeat(3, -1) / 255 * 0.8 + 0.1
            ax.imshow(img)
            m = m2[ci].reshape(GRID, GRID)
            q = m / m.max() if m.max() > 0 else m
            heat = np.kron(q, np.ones((16, 16)))
            ax.imshow(heat, cmap="Reds", alpha=0.65 * heat, vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])

            def cont(obj: str, kind: str) -> None:
                if obj in full and slot in full[obj]:
                    col, ls = styles[kind]
                    ax.contour(full[obj][slot].astype(float), levels=[0.5], colors=[col], linestyles=[ls],
                               linewidths=1.6)

            for x in roles.get("references", []):
                cont(x, "reference")
            for x in roles.get("confusers", []):
                if x != contrast_obj:
                    cont(x, "confuser")
            if contrast_obj:
                cont(contrast_obj, "contrast")
            if roles.get("target"):
                cont(roles["target"], "target")
            fr = {o: d[slot].reshape(-1) for o, d in frame["frac"].items() if slot in d}
            s = map_stats(m2[ci], fr, roles, contrast_obj)
            txt = f"target {s['target_share']:.2f} (area {s['target_area']:.2f})"
            if s["maxconf_obj"]:
                txt += f"\nmax conf {s['maxconf_share']:.2f} ({s['maxconf_obj']})"
            if contrast_obj:
                txt += f"\ncontrast obj {s['contrast_obj_share']:.2f}"
            ax.set_title(f"{CAM_NAME[slot]}  |  {txt}", fontsize=7.5)
        axes[r, 0].set_ylabel(title, fontsize=7.5)
    handles = [Line2D([], [], color=col, ls=ls, lw=1.6, label=k) for k, (col, ls) in styles.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False)
    ins = {v: str(c["instruction"]) for v, c in caps.items()}
    fig.suptitle(f"{fid}\n" + "\n".join(f"{v}: {t}" for v, t in ins.items()), fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- commands


def tokenizer_of(pre: Any) -> Any:
    tk = getattr(pre, "tokenizer", None)
    if tk is None:
        from common import load_tokenizer

        tk = load_tokenizer()
    return tk


def cmd_run(a: argparse.Namespace) -> None:
    import torch

    index = Path(a.index)
    rows = load_index(index)
    if a.ids:
        keep = set(a.ids.split(","))
        rows = [r for r in rows if r["frame_id"] in keep]
    if a.limit:
        rows = rows[: a.limit]
    out = Path(a.out)
    (out / "npz").mkdir(parents=True, exist_ok=True)
    if a.png:
        (out / "png").mkdir(parents=True, exist_ok=True)
    top = json.loads(Path(a.heads).read_text()) if a.heads else None
    gi = gpu_check(a.min_free_gb)
    loaded = load_model(a.device)
    policy, pre = loaded.policy, loaded.pre
    tk = tokenizer_of(pre)
    install_capture(policy)
    metrics, times, contrasts = [], [], []
    for i, row in enumerate(rows):
        fid = row["frame_id"]
        frame = load_frame(row)
        variants = {"orig": frame["instruction"]}
        cin, cobj = contrast_for(row, frame, not a.no_auto_contrast)
        if cin and not a.no_contrast:
            variants["contrast"] = cin
            contrasts.append({"frame_id": fid, "contrast_instruction": cin, "contrast_target": cobj or ""})
        caps = {}
        for v, ins in variants.items():
            dst = out / "npz" / f"{fid}__{v}.npz"
            if dst.exists() and not a.overwrite:
                caps[v] = dict(np.load(dst))
                continue
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            cap, _ = capture_frame(policy, pre, tk, frame["image"], frame["image2"], frame["state"], ins, a.device)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            np.savez_compressed(dst, **cap)
            caps[v] = cap
        for v, cap in caps.items():
            metrics += frame_metrics(fid, v, cap, frame, cobj, top)
        if a.png:
            overlay_png(out / "png" / f"{fid}.png", fid, frame, caps, cobj)
        if (i + 1) % 20 == 0 or i + 1 == len(rows):
            print(f"[attn_map] {i + 1}/{len(rows)}  {np.mean(times) if times else 0:.2f} s/forward", flush=True)
    write_csv(out / "metrics.csv", metrics)
    if contrasts:
        with open(out / "contrast.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(contrasts[0]))
            w.writeheader()
            w.writerows(contrasts)
    info = {"n_frames": len(rows), "forward_s_mean": float(np.mean(times)) if times else None,
            "max_mem_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "gpu_at_start": gi}
    (out / "run_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


def split_of(row: dict, calib_frac: float) -> str:
    if row.get("split"):
        return row["split"]
    h = int(hashlib.sha1(row["frame_id"].encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "calib" if h < calib_frac else "eval"


def cmd_heads(a: argparse.Namespace) -> None:
    rows = [r for r in load_index(Path(a.index)) if split_of(r, a.calib_frac) == "calib"]
    out = Path(a.out)
    score = {d: np.zeros((N_LAYERS, 8)) for d in ("t2i", "i2t")}
    n = {d: 0 for d in score}
    for r in rows:
        p = out / "npz" / f"{r['frame_id']}__orig.npz"
        if not p.exists():
            continue
        cap, frame = dict(np.load(p)), load_frame(r)
        tgt = frame["roles"].get("target")
        ps = phrase_sets(cap)
        if not tgt or tgt not in frame["frac"] or "target" not in ps:
            continue
        idx = ps["target"][1]
        for d in score:
            a_ = cap[d].astype(np.float32)
            for ci, s in enumerate(CAM_SLOTS):
                f = frame["frac"][tgt].get(s)
                if f is None or f.sum() < a.min_target_patches:
                    continue
                m = a_[:, :, idx].mean(2) if d == "t2i" else a_[:, :, :, idx].sum(3)  # (L, H, 512)
                m = m[:, :, ci * N_IMG : (ci + 1) * N_IMG]
                q = m / np.maximum(m.sum(-1, keepdims=True), 1e-12)
                score[d] += (q * f.reshape(-1)).sum(-1)
                n[d] += 1
    res = {}
    for d in score:
        s = score[d] / max(n[d], 1)
        order = np.dstack(np.unravel_index(np.argsort(-s, axis=None), s.shape))[0][: a.k]
        res[d] = [[int(L), int(h), round(float(s[L, h]), 4)] for L, h in order]
    res["n_calib_maps"] = n
    res["calib_frames"] = len(rows)
    Path(a.heads_out or out / "heads.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


def cmd_metrics(a: argparse.Namespace) -> None:
    out = Path(a.out)
    top = json.loads(Path(a.heads).read_text()) if a.heads else None
    metrics = []
    cmap = {}
    if (out / "contrast.csv").exists():
        cmap = {c["frame_id"]: c["contrast_target"] or None for c in csv.DictReader(open(out / "contrast.csv"))}
    for r in load_index(Path(a.index)):
        frame = load_frame(r)
        cobj = (r.get("contrast_target") or "").strip() or cmap.get(r["frame_id"])
        for v in ("orig", "contrast"):
            p = out / "npz" / f"{r['frame_id']}__{v}.npz"
            if p.exists():
                metrics += frame_metrics(r["frame_id"], v, dict(np.load(p)), frame, cobj, top)
    write_csv(Path(a.csv_out or out / "metrics.csv"), metrics)
    print(f"{len(metrics)} rows")


def cmd_validate(a: argparse.Namespace) -> None:
    import torch

    rows = load_index(Path(a.index))
    row = next(r for r in rows if r["frame_id"] == a.frame_id) if a.frame_id else rows[0]
    frame = load_frame(row)
    gi = gpu_check(a.min_free_gb)
    torch.cuda.reset_peak_memory_stats()
    loaded = load_model(a.device)
    policy, pre = loaded.policy, loaded.pre
    tk = tokenizer_of(pre)
    mem_model = torch.cuda.memory_allocated() / 2**30
    rep: dict[str, Any] = {"frame": row["frame_id"], "gpu_at_start": gi,
                           "image_features_order": list(policy.config.image_features)}
    batch = pre(wire_batch(frame["image"], frame["image2"], frame["state"], frame["instruction"]))
    noise = fixed_noise(policy, a.device)
    plain = run_chunk(policy, batch, noise)  # warm-up + reference (no hooks installed yet)
    tp = []
    for _ in range(3):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        plain2 = run_chunk(policy, batch, fixed_noise(policy, a.device))
        torch.cuda.synchronize()
        tp.append(time.perf_counter() - t0)
    rep["plain_repeat_max_abs_diff"] = float((plain2 - plain).abs().max())
    install_capture(policy)
    hooked_off = run_chunk(policy, batch, fixed_noise(policy, a.device))
    rep["hooks_installed_capture_off_max_abs_diff"] = float((hooked_off - plain).abs().max())
    torch.cuda.reset_peak_memory_stats()
    tc = []
    for _ in range(3):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        cap, chunk = capture_frame(policy, pre, tk, frame["image"], frame["image2"], frame["state"],
                                   frame["instruction"], a.device)
        torch.cuda.synchronize()
        tc.append(time.perf_counter() - t0)
    rep["capture_max_abs_diff_vs_plain"] = float((chunk - plain).abs().max())
    rep["capture_bit_identical"] = bool(torch.equal(chunk, plain))
    t0 = time.perf_counter()
    buf = Path(a.out) / "validate_tmp.npz"
    buf.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(buf, **cap)
    rep["npz_write_s"] = round(time.perf_counter() - t0, 3)
    rep["npz_mb"] = round(buf.stat().st_size / 2**20, 2)
    buf.unlink()
    diag = json.loads(str(cap["diag"]))
    rep["rowsum_max_abs_err"] = diag["rowsum_err"]
    rep["prefix_mask"] = diag["mask"]
    rep["expert_steps"] = diag["exp_steps"]
    blk = cap["block"].mean(1)  # (L, 3 rows, 4 cols)
    rep["vlm_region_mass_headmean"] = {
        f"L{L}": {rn: [round(float(x), 4) for x in blk[L, ri]] for ri, rn in enumerate(("cam1", "cam2", "text"))}
        for L in (0, 3, 5, 7, 10, 15, 17)}
    rep["vlm_region_mass_cols"] = ["cam1", "cam2", "cam3", "text"]
    eb = cap["exp_block"].mean(1)
    rep["expert_mass_headmean"] = {f"L{L}": [round(float(x), 4) for x in eb[L]] for L in (0, 5, 10, 17)}
    rep["expert_mass_cols"] = ["cam1", "cam2", "cam3", "text", "suffix"]
    rep["tokens"] = [str(t) for t in cap["tokens"]]
    rep["phrases"] = json.loads(str(cap["phrases"]))
    rep["time_plain_forward_s"] = round(float(np.median(tp)), 3)
    rep["time_capture_forward_s"] = round(float(np.median(tc)), 3)
    rep["mem_model_gb"] = round(mem_model, 2)
    rep["mem_peak_capture_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    # orientation / patch order: bright square in the top-left quadrant of the wire image → which SigLIP patch
    # features change (vision tower + projector, the image tokens the prefix sees)
    orient = {}
    for slot in CAM_SLOTS:
        for name, (r0, c0) in {"top_left": (16, 16), "bottom_right_of_top_left": (64, 160)}.items():
            img = frame[slot].copy()
            img[r0 : r0 + 48, c0 : c0 + 48] = 255
            ims = {k: frame[k] for k in CAM_SLOTS}
            ims[slot] = img
            b0 = pre(wire_batch(frame["image"], frame["image2"], frame["state"], frame["instruction"]))
            b1 = pre(wire_batch(ims["image"], ims["image2"], frame["state"], frame["instruction"]))
            with torch.inference_mode():
                f0 = policy.model.paligemma_with_expert.embed_image(policy._preprocess_images(b0)[0][CAM_SLOTS.index(slot)])
                f1 = policy.model.paligemma_with_expert.embed_image(policy._preprocess_images(b1)[0][CAM_SLOTS.index(slot)])
            d = (f1 - f0).float().norm(dim=-1)[0].reshape(GRID, GRID).cpu().numpy()
            r, c = np.unravel_index(d.argmax(), d.shape)
            exp_r = list(range(r0 // 16, (r0 + 48 + 15) // 16))
            exp_c = list(range(c0 // 16, (c0 + 48 + 15) // 16))
            inside = d[exp_r[0] : exp_r[-1] + 1, exp_c[0] : exp_c[-1] + 1].sum() / d.sum()
            orient[f"{CAM_NAME[slot]}:{name}"] = {"square_px_rows_cols": [r0, r0 + 48, c0, c0 + 48],
                                                  "expected_patch_rows": exp_r, "expected_patch_cols": exp_c,
                                                  "argmax_patch": [int(r), int(c)],
                                                  "feature_change_share_in_expected": round(float(inside), 3)}
    rep["orientation"] = orient
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "validate.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("tokens",)}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common_args(p: argparse.ArgumentParser, model: bool) -> None:
        p.add_argument("--index", required=True, help="frames/index.csv")
        p.add_argument("--out", default=str(OUT_DEFAULT / "run"))
        if model:
            p.add_argument("--device", default="cuda")
            p.add_argument("--min-free-gb", type=float, default=20.0)

    p = sub.add_parser("run")
    common_args(p, True)
    p.add_argument("--ids", default="", help="comma-separated frame_ids (default: all)")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--heads", default="", help="heads.json from `heads` (adds top-heads metric rows)")
    p.add_argument("--no-contrast", action="store_true")
    p.add_argument("--no-auto-contrast", action="store_true",
                   help="only explicit contrast_instruction / contrast_target columns (default: auto rule for PP-O / PP-S)")
    p.add_argument("--png", action="store_true", help="overlay PNG per frame")
    p.add_argument("--overwrite", action="store_true", help="recompute existing npz")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("heads")
    common_args(p, False)
    p.add_argument("--calib-frac", type=float, default=0.3, help="hash split when index.csv has no `split` column")
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--min-target-patches", type=float, default=1.0, help="min target area (in patches) per camera")
    p.add_argument("--heads-out", default="")
    p.set_defaults(fn=cmd_heads)
    p = sub.add_parser("metrics")
    common_args(p, False)
    p.add_argument("--heads", default="")
    p.add_argument("--csv-out", default="")
    p.set_defaults(fn=cmd_metrics)
    p = sub.add_parser("validate")
    common_args(p, True)
    p.add_argument("--frame-id", default="")
    p.set_defaults(fn=cmd_validate)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
