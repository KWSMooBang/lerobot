"""Expert-only input store for VPD runs that decompose action-expert matrices only (config A).

Per observation (fixed flow noise ε and time t, see PREREG addendum B) the store keeps what every masked forward
from layer `start` needs, so training never runs the vision tower or the 968-token prefix again:

    suffix  [50, 1024] f32      expert hidden state at the input of layer `start` (model dtype in info.json)
    adarms  [1024] f32          adaRMS condition (time embedding; model dtype in info.json)
    kv      [nL, 2, P, 256] bf16  VLM keys (post-RoPE) / values of layers start..17 over the valid prefix tokens
                                 (agentview 256, wrist 256, prompt tokens; the empty camera and text padding dropped),
                                 zero-padded to P = 712
    nvalid  int16               valid prefix tokens; suffix positions = nvalid + 0..49
    seg     int8 [P]            segment id of each cached key (0 agentview, 1 wrist, 2 BOS, 3 task, 4 state,
                                 5 template; 7 = padding), as T021/T028/T038 `prompt_layout`
    vref    f32 [50, 7]         target velocity from the joint path (PI05 training forward) — fast-path check
    meta.parquet                episode, frame/call, t, set, instruction, ...

bf16 is stored as uint16 (numpy has no bf16) and viewed back with torch.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor

import pi05_vpd as pv
from lerobot.policies.common.vla_utils import prepare_attention_masks_4d

P_MAX = 712  # 2 × 256 image tokens + tokenizer_max_length 200
PAD_SEG = 7
SEGMENTS = ["img_agentview", "img_wrist", "bos", "task", "state", "template", "action"]


def lang_segments(tok: Any, ids: list[int]) -> list[int]:
    """Segment id per non-pad language token of pi05's prompt 'Task: <task>, State: <nums>;\\nAction: '.
    Copied from T021/T028 `serve/activations.py` (branch exp/sc-rich-acts) so the anchor uses the same split."""
    seg = []
    body = ids[1:] if ids and ids[0] == tok.bos_token_id else ids
    text = tok.decode(body)
    a = text.index("Task: ") + len("Task: ")
    b = text.index(", State: ")
    c = b + len(", State: ")
    d = text.index(";\nAction")
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    if enc["input_ids"] != body:
        raise ValueError(f"re-tokenized prompt differs from the batch tokens: {text!r}")
    if len(body) != len(ids):
        seg.append(2)
    for s, e in enc["offset_mapping"]:
        mid = (s + e) / 2
        seg.append(3 if a <= mid < b else 4 if c <= mid < d else 5)
    return seg


def find_tokenizer(pre: Any) -> Any:
    for step in getattr(pre, "steps", ()):
        tok = getattr(step, "input_tokenizer", None)
        if tok is not None:
            return tok
    raise SystemExit("no tokenizer step in the policy preprocessor")


def _u16(t: Tensor) -> np.ndarray:
    return t.detach().to(torch.bfloat16).contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


def _bf16(a: np.ndarray, device: torch.device | str) -> Tensor:
    return torch.from_numpy(np.ascontiguousarray(a).view(np.int16)).view(torch.bfloat16).to(device, non_blocking=True)


class StoreWriter:
    def __init__(self, root: Path, n: int, n_layers: int, start: int, d_ae: int = 1024, chunk: int = 50, hd: int = 256, adim: int = 7) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.n = n

        def mm(name: str, dt: Any, shape: tuple[int, ...]) -> np.memmap:
            return np.lib.format.open_memmap(root / f"{name}.npy", "w+", dt, shape)

        self.kv = mm("kv", np.uint16, (n, n_layers, 2, P_MAX, hd))
        self.suffix = mm("suffix", np.float32, (n, chunk, d_ae))  # f32 holds bf16 or f32 exactly; dtype in info
        self.adarms = mm("adarms", np.float32, (n, d_ae))
        self.nvalid = mm("nvalid", np.int16, (n,))
        self.seg = mm("seg", np.int8, (n, P_MAX))
        self.vref = mm("vref", np.float32, (n, chunk, adim))
        self.meta: list[dict[str, Any]] = []
        self.info = {"start": start, "layers": list(range(start, start + n_layers)), "P": P_MAX, "n": n}

    def write(self, rows: slice, ec: pv.ExpertCache, nvalid: Tensor, seg: np.ndarray, vref: Tensor, meta: list[dict[str, Any]]) -> None:
        B = ec.batch
        P = ec.kv[ec.start][0].shape[2]
        kv = torch.stack([torch.stack([ec.kv[L][0][:, 0], ec.kv[L][1][:, 0]], 1) for L in sorted(ec.kv)], 1)  # B,nL,2,P,hd
        self.kv[rows, :, :, :P] = _u16(kv)
        self.kv[rows, :, :, P:] = 0
        self.suffix[rows] = ec.suffix.float().cpu().numpy()
        self.adarms[rows] = ec.adarms.float().cpu().numpy()
        self.info["suffix_dtype"] = str(ec.suffix.dtype).removeprefix("torch.")
        self.info["adarms_dtype"] = str(ec.adarms.dtype).removeprefix("torch.")
        self.nvalid[rows] = nvalid.cpu().numpy().astype(np.int16)
        s = np.full((B, P_MAX), PAD_SEG, np.int8)
        s[:, : seg.shape[1]] = seg
        self.seg[rows] = s
        self.vref[rows] = vref.float().cpu().numpy()
        self.meta += meta

    def close(self, extra: dict[str, Any] | None = None) -> None:
        for a in (self.kv, self.suffix, self.adarms, self.nvalid, self.seg, self.vref):
            a.flush()
        pd.DataFrame(self.meta).to_parquet(self.root / "meta.parquet", index=False)
        (self.root / "info.json").write_text(json.dumps({**self.info, **(extra or {})}, indent=1, default=str) + "\n")
        (self.root / "done").write_text("ok\n")


class Store:
    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        if not (self.root / "done").exists():
            raise SystemExit(f"{self.root}: store incomplete (no 'done')")
        self.info = json.loads((self.root / "info.json").read_text())
        self.kv = np.load(self.root / "kv.npy", mmap_mode="r")
        self.suffix = np.load(self.root / "suffix.npy", mmap_mode="r")
        self.adarms = np.load(self.root / "adarms.npy", mmap_mode="r")
        self.nvalid = np.load(self.root / "nvalid.npy")
        self.seg = np.load(self.root / "seg.npy", mmap_mode="r")
        self.vref = np.load(self.root / "vref.npy", mmap_mode="r")
        self.meta = pd.read_parquet(self.root / "meta.parquet")
        self.start = int(self.info["start"])
        self.layers = list(self.info["layers"])

    def __len__(self) -> int:
        return len(self.nvalid)

    def host_batch(self, idx: np.ndarray) -> dict[str, np.ndarray]:
        """Gather rows (sorted for locality) into contiguous host arrays, truncated to the batch's max nvalid."""
        idx = np.asarray(idx)
        nv = self.nvalid[idx].astype(np.int64)
        P = int(nv.max())
        return {
            "kv": np.ascontiguousarray(self.kv[idx, :, :, :P]),
            "suffix": np.ascontiguousarray(self.suffix[idx]),
            "adarms": np.ascontiguousarray(self.adarms[idx]),
            "seg": np.ascontiguousarray(self.seg[idx, :P]),
            "vref": np.ascontiguousarray(self.vref[idx]),
            "nvalid": nv,
            "idx": idx,
        }

    def to_cache(self, hb: dict[str, np.ndarray], device: torch.device | str) -> pv.ExpertCache:
        kv = _bf16(hb["kv"], device)  # B, nL, 2, P, hd
        B, _, _, P, _ = kv.shape
        nv = torch.from_numpy(hb["nvalid"]).to(device)
        kvd = {L: (kv[:, i, 0][:, None], kv[:, i, 1][:, None]) for i, L in enumerate(self.layers)}
        S = hb["suffix"].shape[1]
        kmask = torch.arange(P, device=device)[None] < nv[:, None]
        att2d = torch.cat([kmask, torch.ones(B, S, dtype=torch.bool, device=device)], 1)[:, None, :].expand(B, S, P + S)
        att4d = prepare_attention_masks_4d(att2d).to(torch.float32)
        pos = nv[:, None] + torch.arange(S, device=device)[None]
        return pv.ExpertCache(
            self.start,
            torch.from_numpy(hb["suffix"]).to(device, getattr(torch, self.info["suffix_dtype"])),
            torch.from_numpy(hb["adarms"]).to(device, getattr(torch, self.info["adarms_dtype"])),
            kvd, att4d, pos,
            {"ae": torch.ones(B, S, dtype=torch.bool, device=device)}, seg=torch.from_numpy(hb["seg"].astype(np.int64)).to(device),
        )
