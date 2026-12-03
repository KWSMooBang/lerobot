"""T045 CPU forwards of pi05's VLM prefix for the instruction-embedding map (no GPU, no denoising).

Only the PaliGemma prefix pass runs (embed_prefix → Gemma 18 layers), exactly as in sample_actions / T028's
rich_extract.multi_noise. Hooks keep every decoder-layer output (and the layer-0 input = token embeddings) at the
language positions. Per prompt we store
  seg      (19, 6, 2048) f32  segment means like T028 vlm_seg (index 0 = layer-0 input, 1..18 = layer 0..17 output);
                              segment order agentview, wrist, BOS, task (instruction), state, template
  tok      (19, N, 2048) f32  every language token (N = non-pad prompt tokens, padded with 0 to the max N)
  lang_ids / lang_seg / lang_valid   like T028
Subcommands (all CPU, --threads ≤ 8):
  repro       call 0 of a few recorded episodes with their own images → compare with T028 vlm_seg / vlm_tok_pc
  textonly    41 sentences with every camera masked (img_masks False, as the pipeline does for the empty camera)
  fixedscene  41 sentences × reference scenes (same image + state for every sentence)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

SHORTCUT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SHORTCUT), str(SHORTCUT / "serve"), str(SHORTCUT / "parallel")]

from serve.activations import IMG_TOKENS, PAD, RICH_TOK_LAYERS, lang_segments  # noqa: E402

from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS  # noqa: E402

RICH = Path("/outputs/VLA-shortcut-exps/rich_acts")
OLD_ROOT, NEW_ROOT = "/outputs/VLA-shortcut-exps/kubectl/", "/outputs/VLA-shortcut-exps/experiments/"  # 11-27 move
N_SEG = 6


def goal_rows() -> list[dict[str, str]]:
    with open(RICH / "manifest.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["set"] == "goal"]
    for r in rows:
        r["obs_path"] = r["obs_path"].replace(OLD_ROOT, NEW_ROOT)
    return rows


def sentences(rows: list[dict[str, str]]) -> list[tuple[str, str]]:
    """(task, instruction) for G1..G10 then g01..g31."""
    seen: dict[str, str] = {}
    for r in rows:
        seen.setdefault(r["task"], r["instruction"])
    key = lambda t: (t[0] == "g", int(t[1:]))  # noqa: E731
    return [(t, seen[t]) for t in sorted(seen, key=key)]


class Prefix:
    """pi05 prefix pass on CPU with hooks on the Gemma decoder layers."""

    def __init__(self, threads: int):
        torch.set_num_threads(threads)
        from serve.engine import load_any
        from transformers import AutoTokenizer

        self.L = load_any(os.environ.get("SC_CKPT", "lerobot/pi05_libero_finetuned"), None, "libero_goal", 10, "cpu")
        self.tok = AutoTokenizer.from_pretrained(os.environ["SC_TOKENIZER_DIR"])
        self.policy = self.L.policy
        self.model = self.policy.model
        lm = self.model.paligemma_with_expert.paligemma.model.language_model
        if hasattr(lm, "config"):
            lm.config._attn_implementation = "eager"  # noqa: SLF001  (as in T028)
        self.layers = lm.layers
        self.h: dict[int, torch.Tensor] = {}
        for i, layer in enumerate(self.layers):
            layer.register_forward_hook(self._hook(i + 1))
        self.layers[0].register_forward_pre_hook(self._pre, with_kwargs=True)
        self.n_img = len(self.policy.config.image_features)

    def _hook(self, i: int) -> Any:
        def hook(_m: Any, _inp: Any, out: Any) -> None:
            self.h[i] = (out[0] if isinstance(out, tuple) else out).float()

        return hook

    def _pre(self, _m: Any, args: Any, kwargs: Any = None) -> None:
        x = args[0] if args else (kwargs or {}).get("hidden_states")
        self.h[0] = x.float()

    def batch(self, obs: list[dict[str, np.ndarray]], instr: list[str]) -> dict[str, Any]:
        from serve.engine import LIBERO_IMAGE_MAP, Engine

        return self.L.pre(Engine.wire_batch(SimpleNamespace(image_map=LIBERO_IMAGE_MAP), obs, instr))

    @torch.inference_mode()
    def run(self, obs: list[dict[str, np.ndarray]], instr: list[str], mask_images: bool) -> dict[str, np.ndarray]:
        from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks

        b = self.batch(obs, instr)
        images, img_masks = self.policy._preprocess_images(b)  # noqa: SLF001
        if mask_images:  # every camera like the empty third one: its tokens are padding (no key, no query)
            img_masks = [torch.zeros_like(m) for m in img_masks]
        states, state_masks = self.policy._prepare_memory_states(b)  # noqa: SLF001
        tokens, masks = b[OBS_LANGUAGE_TOKENS], b[OBS_LANGUAGE_ATTENTION_MASK].bool()
        embs, pad, att = self.model.embed_prefix(images, img_masks, tokens, masks, states, state_masks)
        att2d = make_att_2d_masks(pad, att)
        pos = torch.cumsum(pad, dim=1) - 1
        mask_dtype = embs.dtype if getattr(self.model, "use_typed_attention_masks", False) else None
        m4 = self.model._prepare_attention_masks_4d(att2d, dtype=mask_dtype)  # noqa: SLF001
        self.h = {}
        self.model.paligemma_with_expert.forward(
            attention_mask=m4, position_ids=pos, past_key_values=None, inputs_embeds=[embs, None], use_cache=False
        )
        B, Lt = tokens.shape  # noqa: N806
        off = self.n_img * IMG_TOKENS
        nv = masks.sum(1)
        N = int(nv.max())  # noqa: N806
        H = torch.stack([self.h[i] for i in range(len(self.layers) + 1)], 1)  # (B, 19, P, D)
        seg_mean = np.zeros((B, H.shape[1], N_SEG, H.shape[-1]), np.float32)
        tok = np.zeros((B, H.shape[1], N, H.shape[-1]), np.float32)
        ids = np.full((B, N), -1, np.int32)
        lseg = np.full((B, N), PAD, np.int8)
        for j in range(B):
            lid = tokens[j][masks[j]].tolist()
            ls = lang_segments(self.tok, lid)
            p = torch.nonzero(masks[j]).flatten() + off
            n = len(lid)
            tok[j, :, :n] = H[j][:, p].numpy()
            ids[j, :n], lseg[j, :n] = lid, ls
            seg = np.full(H.shape[2], PAD)
            if not mask_images:
                for c in range(min(self.n_img, 2)):
                    seg[c * IMG_TOKENS : (c + 1) * IMG_TOKENS] = c
            seg[p.numpy()] = ls
            for s in range(N_SEG):
                sel = np.nonzero(seg == s)[0]
                if len(sel):
                    seg_mean[j, :, s] = H[j][:, sel].mean(1).numpy()
        return {"seg": seg_mean, "tok": tok, "lang_ids": ids, "lang_seg": lseg, "lang_valid": ids >= 0}


def call0(path: str) -> dict[str, np.ndarray]:
    with np.load(path) as d:
        return {"image": d["image"][0], "image2": d["image2"][0], "state": d["state"][0]}


def run_batches(P: Prefix, obs: list, instr: list, mask: bool, bs: int) -> dict[str, np.ndarray]:  # noqa: N803
    parts: list[dict[str, np.ndarray]] = []
    for lo in range(0, len(obs), bs):
        t0 = time.time()
        parts.append(P.run(obs[lo : lo + bs], instr[lo : lo + bs], mask))
        print(f"[fwd] {lo + len(parts[-1]['seg'])}/{len(obs)} {time.time() - t0:.1f}s", flush=True)
    N = max(p["tok"].shape[2] for p in parts)  # noqa: N806
    out: dict[str, list[np.ndarray]] = {}
    for p in parts:
        pad = N - p["tok"].shape[2]
        p["tok"] = np.pad(p["tok"], ((0, 0), (0, 0), (0, pad), (0, 0)))
        p["lang_ids"] = np.pad(p["lang_ids"], ((0, 0), (0, pad)), constant_values=-1)
        p["lang_seg"] = np.pad(p["lang_seg"], ((0, 0), (0, pad)), constant_values=PAD)
        p["lang_valid"] = np.pad(p["lang_valid"], ((0, 0), (0, pad)))
        for k, v in p.items():
            out.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in out.items()}


def cmd_repro(a: argparse.Namespace) -> None:
    rows = {r["episode"]: r for r in goal_rows()}
    eps = a.episodes.split(",")
    P = Prefix(a.threads)  # noqa: N806
    t0 = time.time()
    res = run_batches(P, [call0(rows[e]["obs_path"]) for e in eps], [rows[e]["instruction"] for e in eps], False, a.bs)
    sec = time.time() - t0
    pcb = np.load(RICH / "pca_bases.npz")
    report: dict[str, Any] = {"episodes": eps, "sec": round(sec, 1), "per_episode": {}}
    for j, e in enumerate(eps):
        z = np.load(RICH / rows[e]["path"])
        ref = z["vlm_seg"][0].astype(np.float32)  # (18, 6, D)
        new = res["seg"][j, 1:]
        valid = z["lang_valid"][0]
        n = int(valid.sum())
        ids_ok = bool(np.array_equal(z["lang_ids"][0][:n], res["lang_ids"][j][:n]))
        rec: dict[str, Any] = {"ids_equal": ids_ok, "seg": {}}
        for s, name in enumerate(["agentview", "wrist", "bos", "task", "state", "template"]):
            d = new[:, s] - ref[:, s]
            rel = np.linalg.norm(d, axis=-1) / np.maximum(np.linalg.norm(ref[:, s], axis=-1), 1e-6)
            cos = (new[:, s] * ref[:, s]).sum(-1) / (
                np.linalg.norm(new[:, s], axis=-1) * np.linalg.norm(ref[:, s], axis=-1) + 1e-9
            )
            rec["seg"][name] = {"rel_err_max": float(rel.max()), "rel_err_median": float(np.median(rel)),
                                "cos_min": float(cos.min()), "rel_err_per_layer": [round(float(x), 5) for x in rel]}  # fmt: skip
        # token PCs (instruction tokens only) at the 7 token layers
        tsel = z["lang_seg"][0][:n] == 3
        tk = {}
        for jj, L in enumerate(RICH_TOK_LAYERS):
            mean, comp = pcb[f"vlm_tok/L{L}/mean"], pcb[f"vlm_tok/L{L}/components"][:256]
            pc_new = (res["tok"][j, L + 1, :n] - mean) @ comp.T
            pc_ref = z["vlm_tok_pc"][0, jj, :n].astype(np.float32)
            dd = np.linalg.norm(pc_new[tsel] - pc_ref[tsel], axis=-1) / np.linalg.norm(pc_ref[tsel], axis=-1)
            tk[f"L{L}"] = {"rel_err_max": float(dd.max()), "rel_err_median": float(np.median(dd))}
        rec["tok_pc_task"] = tk
        report["per_episode"][e] = rec
        print(e, ids_ok, {k: round(v["rel_err_max"], 4) for k, v in rec["seg"].items()},
              {k: round(v["rel_err_max"], 4) for k, v in tk.items()}, flush=True)  # fmt: skip
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "repro_check.json").write_text(json.dumps(report, indent=1))
    np.savez_compressed(out / "repro_forward.npz", **res, episodes=np.asarray(eps))


def cmd_textonly(a: argparse.Namespace) -> None:
    rows = goal_rows()
    sents = sentences(rows)
    by = {(r["task"], int(r["init"])): r for r in rows}
    P = Prefix(a.threads)  # noqa: N806
    common = call0(by[a.common_state.split(":")[0], int(a.common_state.split(":")[1])]["obs_path"])
    res = {}
    t0 = time.time()
    # own: each sentence's own init-0 call-0 state text; common: one state text for all sentences
    for variant in ("own", "common"):
        obs = [call0(by[t, 0]["obs_path"]) if variant == "own" else common for t, _ in sents]
        r = run_batches(P, obs, [s for _, s in sents], True, a.bs)
        res.update({f"{variant}_{k}": v for k, v in r.items()})
    sec = time.time() - t0
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "textonly.npz", **res, tasks=np.asarray([t for t, _ in sents]),
                        instructions=np.asarray([s for _, s in sents]), common_state=np.asarray(a.common_state),
                        sec=np.asarray(sec))  # fmt: skip
    print(f"[textonly] {sec:.0f}s", flush=True)


def cmd_fixedscene(a: argparse.Namespace) -> None:
    rows = goal_rows()
    sents = sentences(rows)
    by = {(r["task"], int(r["init"])): r for r in rows}
    refs = [(x.split(":")[0], int(x.split(":")[1])) for x in a.scenes.split(",")]
    P = Prefix(a.threads)  # noqa: N806
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for t_ref, i_ref in refs:
        dst = out / f"fixedscene_{t_ref}_i{i_ref:02d}.npz"
        if dst.exists():
            continue
        o = call0(by[t_ref, i_ref]["obs_path"])
        t0 = time.time()
        r = run_batches(P, [o] * len(sents), [s for _, s in sents], False, a.bs)
        sec = time.time() - t0
        # keep token vectors at the 7 T028 layers + embeddings only (disk)
        keep = [0] + [L + 1 for L in RICH_TOK_LAYERS]
        r["tok"] = r["tok"][:, keep]
        np.savez_compressed(dst, **r, tok_layers=np.asarray(keep), tasks=np.asarray([t for t, _ in sents]),
                            scene=np.asarray(f"{t_ref}:{i_ref}"), sec=np.asarray(sec))  # fmt: skip
        print(f"[fixedscene] {t_ref}:{i_ref} {sec:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("repro", "textonly", "fixedscene"):
        p = sp.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--threads", type=int, default=8)
        p.add_argument("--bs", type=int, default=8)
        if name == "repro":
            p.add_argument("--episodes", default="ctl_t00_train_i00,ctl_t07_train_i03,g10_i00,g27_i05,g16_i09,g30_i00")
        if name == "textonly":
            p.add_argument("--common-state", default="G1:0")
        if name == "fixedscene":
            p.add_argument("--scenes", default="G2:0,G7:0,G9:0")
    a = ap.parse_args()
    if a.threads > 8:
        raise SystemExit("T045: CPU workers ≤ 8")
    {"repro": cmd_repro, "textonly": cmd_textonly, "fixedscene": cmd_fixedscene}[a.cmd](a)


if __name__ == "__main__":
    main()
