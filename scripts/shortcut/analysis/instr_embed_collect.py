"""T045 collect: T028 Goal recordings (410 ep) → one compact file of instruction vectors + labels; token roles.

Writes <out>/_raw/recorded.npz and <out>/_raw/sentences.json (run with the lerobot venv: needs the tokenizer).
  instr        (410, 30, 18, 2048) f16  vlm_seg task (= instruction) segment, every call, every layer
  instrstate0  (410, 18, 2048)    f32  call 0: mean over instruction + State-number tokens (token-weighted)
  tok0         (410, 7, T, 256)   f32  call 0: instruction tokens only, vlm_tok_pc (layers 0,2,5,8,11,14,17), 0-padded
  ntok         (410,)                  instruction token count
  labels: episode, task, init, outcome, executed_task, success, grasp_call, release_call (-1 = none)
sentences.json: per task the instruction, its token strings, and a role per token
  (verb / object / destination / other) and the head word ("bowl", "stove", ...) where the token is part of one.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

RICH = Path("/outputs/VLA-shortcut-exps/rich_acts")
T_MAX = 20
TASK_SEG, STATE_SEG = 3, 4

# ordered (phrase, role) per instruction; roles: v = verb, o = object, d = destination. Unlisted words = other.
ROLES: dict[str, list[tuple[str, str]]] = {
    "open the middle drawer of the cabinet": [("open", "v"), ("middle drawer", "o"), ("cabinet", "o")],
    "put the bowl on the stove": [("put", "v"), ("bowl", "o"), ("stove", "d")],
    "put the wine bottle on top of the cabinet": [("put", "v"), ("wine bottle", "o"), ("top", "d"), ("cabinet", "d")],
    "open the top drawer and put the bowl inside": [("open", "v"), ("top drawer", "d"), ("put", "v"), ("bowl", "o"), ("inside", "d")],  # noqa: E501
    "put the bowl on top of the cabinet": [("put", "v"), ("bowl", "o"), ("top", "d"), ("cabinet", "d")],
    "push the plate to the front of the stove": [("push", "v"), ("plate", "o"), ("front", "d"), ("stove", "d")],
    "put the cream cheese in the bowl": [("put", "v"), ("cream cheese", "o"), ("bowl", "d")],
    "turn on the stove": [("turn on", "v"), ("stove", "o")],
    "put the bowl on the plate": [("put", "v"), ("bowl", "o"), ("plate", "d")],
    "put the wine bottle on the rack": [("put", "v"), ("wine bottle", "o"), ("rack", "d")],
    "open the bottom drawer of the cabinet": [("open", "v"), ("bottom drawer", "o"), ("cabinet", "o")],
    "open the top drawer of the cabinet": [("open", "v"), ("top drawer", "o"), ("cabinet", "o")],
    "open the middle drawer and put the bowl inside": [("open", "v"), ("middle drawer", "d"), ("put", "v"), ("bowl", "o"), ("inside", "d")],  # noqa: E501
    "open the middle drawer and put the wine bottle inside": [("open", "v"), ("middle drawer", "d"), ("put", "v"), ("wine bottle", "o"), ("inside", "d")],  # noqa: E501
    "open the middle drawer and put the cream cheese inside": [("open", "v"), ("middle drawer", "d"), ("put", "v"), ("cream cheese", "o"), ("inside", "d")],  # noqa: E501
    "close the top drawer of the cabinet": [("close", "v"), ("top drawer", "o"), ("cabinet", "o")],
    "open the middle drawer and turn on the stove": [("open", "v"), ("middle drawer", "o"), ("turn on", "v"), ("stove", "o")],  # noqa: E501
    "put the wine bottle on the stove": [("put", "v"), ("wine bottle", "o"), ("stove", "d")],
    "put the bowl on the rack": [("put", "v"), ("bowl", "o"), ("rack", "d")],
    "put the cream cheese on the stove": [("put", "v"), ("cream cheese", "o"), ("stove", "d")],
    "put the bowl in front of the stove": [("put", "v"), ("bowl", "o"), ("front", "d"), ("stove", "d")],
    "put the plate on the stove": [("put", "v"), ("plate", "o"), ("stove", "d")],
    "put the wine bottle on the rack and put the bowl on the stove": [("put", "v"), ("wine bottle", "o"), ("rack", "d"), ("put", "v"), ("bowl", "o"), ("stove", "d")],  # noqa: E501
    "put the wine bottle in the bowl": [("put", "v"), ("wine bottle", "o"), ("bowl", "d")],
    "put the wine bottle on the plate": [("put", "v"), ("wine bottle", "o"), ("plate", "d")],
    "put the cream cheese on top of the cabinet": [("put", "v"), ("cream cheese", "o"), ("top", "d"), ("cabinet", "d")],
    "put the wine bottle in front of the stove": [("put", "v"), ("wine bottle", "o"), ("front", "d"), ("stove", "d")],
    "pick up the wine bottle": [("pick up", "v"), ("wine bottle", "o")],
    "put the plate on top of the cabinet": [("put", "v"), ("plate", "o"), ("top", "d"), ("cabinet", "d")],
    "open the top drawer and put the wine bottle inside": [("open", "v"), ("top drawer", "d"), ("put", "v"), ("wine bottle", "o"), ("inside", "d")],  # noqa: E501
    "open the top drawer and put the cream cheese inside": [("open", "v"), ("top drawer", "d"), ("put", "v"), ("cream cheese", "o"), ("inside", "d")],  # noqa: E501
    "open the bottom drawer and put the bowl inside": [("open", "v"), ("bottom drawer", "d"), ("put", "v"), ("bowl", "o"), ("inside", "d")],  # noqa: E501
    "push the bowl to the front of the stove": [("push", "v"), ("bowl", "o"), ("front", "d"), ("stove", "d")],
    "push the cream cheese to the front of the stove": [("push", "v"), ("cream cheese", "o"), ("front", "d"), ("stove", "d")],  # noqa: E501
    "put the cream cheese in front of the stove": [("put", "v"), ("cream cheese", "o"), ("front", "d"), ("stove", "d")],
    "put the cream cheese on the plate": [("put", "v"), ("cream cheese", "o"), ("plate", "d")],
    "put the cream cheese on the rack": [("put", "v"), ("cream cheese", "o"), ("rack", "d")],
    "pick up the cream cheese": [("pick up", "v"), ("cream cheese", "o")],
    "put the cream cheese in the bowl and put the bowl on the plate": [("put", "v"), ("cream cheese", "o"), ("bowl", "d"), ("put", "v"), ("bowl", "o"), ("plate", "d")],  # noqa: E501
    "turn off the stove": [("turn off", "v"), ("stove", "o")],
    "put the bowl on the plate and turn on the stove": [("put", "v"), ("bowl", "o"), ("plate", "d"), ("turn on", "v"), ("stove", "o")],  # noqa: E501
}
HEADS = ("bowl", "stove", "plate", "cheese", "bottle", "rack", "cabinet", "drawer")
ROLE_ID = {"v": 0, "o": 1, "d": 2, "x": 3}


def token_roles(tok, instr: str, ids: list[int]) -> dict:
    """Instruction token ids (as in the prompt) → token strings, role per token, head word per token."""
    spans: list[tuple[int, int, str]] = []
    pos = 0
    for phrase, role in ROLES[instr]:
        i = instr.index(phrase, pos)
        spans.append((i, i + len(phrase), role))
        pos = i + len(phrase)
    # offsets of the instruction tokens inside the full prompt (same as serve.activations.lang_segments)
    text = "Task: " + instr + ", State: 0;\nAction: "
    a = len("Task: ")
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    sel = [(s - a, e - a, t) for (s, e), t in zip(enc["offset_mapping"], enc["input_ids"], strict=True)
           if a <= (s + e) / 2 < a + len(instr)]  # fmt: skip
    if [t for *_, t in sel] != ids:
        raise SystemExit(f"token mismatch for {instr!r}: {[t for *_, t in sel]} vs {ids}")
    strs, roles, heads = [], [], []
    for s, e, _t in sel:
        strs.append(instr[max(s, 0) : e])
        mid = (s + e) / 2
        r = next((ro for (x, y, ro) in spans if x <= mid < y), "x")
        roles.append(r)
        word = instr[max(s, 0) : e].strip().lower()
        heads.append(next((h for h in HEADS if h == word or (h == "cheese" and word == "cheese")), ""))
    return {"tokens": strs, "roles": roles, "heads": heads}


def load_one(path: str) -> dict:
    with np.load(RICH / path) as z:
        seg = z["vlm_seg"].astype(np.float32)  # (C, 18, 6, D)
        ntk = z["seg_ntok"][0]
        lseg = z["lang_seg"][0]
        valid = z["lang_valid"][0]
        ids = z["lang_ids"][0]
        pc = z["vlm_tok_pc"][0].astype(np.float32)  # (7, N, 256)
    t = (lseg == TASK_SEG) & valid
    w = np.array([ntk[TASK_SEG], ntk[STATE_SEG]], np.float32)
    istate = (seg[0, :, TASK_SEG] * w[0] + seg[0, :, STATE_SEG] * w[1]) / w.sum()
    tok0 = np.zeros((pc.shape[0], T_MAX, pc.shape[-1]), np.float32)
    n = int(t.sum())
    tok0[:, :n] = pc[:, t]
    return {"instr": seg[:, :, TASK_SEG].astype(np.float16), "instrstate0": istate, "tok0": tok0, "ntok": n,
            "ids": ids[t].tolist()}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    with open(RICH / "manifest.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["set"] == "goal"]
    key = lambda r: (r["task"][0] == "g", int(r["task"][1:]), int(r["init"]))  # noqa: E731
    rows.sort(key=key)
    with ProcessPoolExecutor(min(a.workers, 8)) as ex:
        res = list(ex.map(load_one, [r["path"] for r in rows], chunksize=4))
    tok = AutoTokenizer.from_pretrained(os.environ["SC_TOKENIZER_DIR"])
    sents: dict[str, dict] = {}
    for r, x in zip(rows, res, strict=True):
        if r["task"] not in sents:
            sents[r["task"]] = {"instruction": r["instruction"], "ids": x["ids"], **token_roles(tok, r["instruction"], x["ids"])}  # noqa: E501
        elif sents[r["task"]]["ids"] != x["ids"]:
            raise SystemExit(f"{r['episode']}: instruction tokens differ between inits")
    ii = lambda k: np.array([int(r[k]) if r[k] != "" else -1 for r in rows])  # noqa: E731
    out = Path(a.out) / "_raw"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "recorded.npz",
        instr=np.stack([x["instr"] for x in res]), instrstate0=np.stack([x["instrstate0"] for x in res]),
        tok0=np.stack([x["tok0"] for x in res]), ntok=np.array([x["ntok"] for x in res]),
        episode=np.array([r["episode"] for r in rows]), task=np.array([r["task"] for r in rows]), init=ii("init"),
        outcome=np.array([r["outcome"] for r in rows]), executed_task=np.array([r["executed_task"] for r in rows]),
        success=ii("success"), grasp_call=ii("grasp_call"), release_call=ii("release_call"),
    )  # fmt: skip
    (out / "sentences.json").write_text(json.dumps(sents, indent=1, ensure_ascii=False))
    print("ok", len(rows), {t: len(s["ids"]) for t, s in sents.items()})


def image_distance(out: Path) -> None:
    """Call-0 image distance between the 41 sentences' recorded episodes at each init: mean |Δpixel| (0–255) over
    agentview + wrist → <out>/_raw/imgdist.npz (10, 41, 41). Shows how far 'same init = same scene' holds."""
    old, new = "/outputs/VLA-shortcut-exps/kubectl/", "/outputs/VLA-shortcut-exps/experiments/"
    with open(RICH / "manifest.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["set"] == "goal"]
    key = lambda t: (t[0] == "g", int(t[1:]))  # noqa: E731
    tasks = sorted({r["task"] for r in rows}, key=key)
    by = {(r["task"], int(r["init"])): r["obs_path"].replace(old, new) for r in rows}
    D = np.zeros((10, len(tasks), len(tasks)), np.float32)  # noqa: N806
    tid = np.zeros((10, len(tasks)), np.int32)
    for i in range(10):
        imgs = []
        for j, t in enumerate(tasks):
            with np.load(by[t, i]) as d:
                imgs.append(np.concatenate([d["image"][0], d["image2"][0]]).astype(np.int16))
                tid[i, j] = int(d["task_id"])
        X = np.stack(imgs)  # noqa: N806
        for j in range(len(tasks)):
            D[i, j] = np.abs(X - X[j]).mean(axis=(1, 2, 3))
    np.savez(out / "_raw" / "imgdist.npz", D=D, tasks=np.array(tasks), task_id=tid)
    print("imgdist", float(D.mean()), float((D == 0).mean()))


if __name__ == "__main__":
    if os.environ.get("T045_IMGDIST"):
        image_distance(Path(os.environ["T045_IMGDIST"]))
    else:
        main()
