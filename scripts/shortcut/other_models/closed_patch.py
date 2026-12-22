"""T096 / T097 closed-loop context patching for MolmoAct2-LIBERO and GR00T N1.7 LIBERO (patch_lib.py specs).

Same protocol as phase26_patch.py (π0.5): the policy runs in A's scene with A's instruction (variant t_<pair>), and at
every policy call the action generator reads B's context in the chosen region; outcome per episode B > A > other >
none. This driver only maps condition names to patch_lib specs and reuses phase26_patch's runner and summary.

Condition names:
  MolmoAct2 (--checkpoint molmoact2:libero): <region>[_L<a>-<b>][@s<a>-<b>]
     region ∈ all img text task instr post state tail; L = LLM layers (= action-expert blocks, 0-35);
     @s = flow steps 0-9 (step 0 noisiest). k_<region> / v_<region>: keys / values only (img, post).
  GR00T (--checkpoint groot:libero): vl_<region>[_<blocks>][@s<a>-<b>] or feat_<region>[@s..]
     region ∈ all img text instr tail wrap; blocks ∈ textblk (0,4,..,28) imgblk (2,6,..,30) B<a>-<b>;
     vl = after the 4-layer vl self-attention, feat = layer-16 features before it; @s = steps 0-3.
  pre:<cond> / post:<cond>  patch only at calls where nothing / something is held.

Usage: python closed_patch.py run --root <phase dir>/closed --checkpoint molmoact2:libero --tag r1 --gpu 6 \
          --pairs class:follow --conds post,instr,tail,img,post_L18-26,post@s5-9
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "circuit"), str(HERE.parent / "sae")]

import phase26_patch  # noqa: E402

KIND = {"value": ""}


def _range(s: str) -> list[int]:
    a, b = (int(x) for x in s.split("-"))
    return list(range(a, b + 1))


def cond_spec(cond: str, pair: dict) -> dict:
    spec: dict = {"source_map": {pair["instr_a"]: pair["instr_b"]}}
    if ":" in cond:
        when, cond = cond.split(":", 1)
        spec["when"] = when
    if "@s" in cond:
        cond, st = cond.split("@s")
        spec["steps"] = _range(st) if "-" in st else [int(st)]
    if KIND["value"] == "molmoact2":
        m = re.fullmatch(r"(?:(k|v)_)?(all|img|text|task|instr|post|state|tail)(?:_L(\d+-\d+))?", cond)
        if not m:
            raise ValueError(f"bad MolmoAct2 condition {cond}")
        part, rg, lays = m.groups()
        spec["region"] = rg
        if part:
            spec["part"] = part
        if lays:
            spec["layers"] = _range(lays)
    else:
        m = re.fullmatch(r"(vl|feat)_(all|img|text|instr|tail|wrap)(?:_(textblk|imgblk|B\d+-\d+))?", cond)
        if not m:
            raise ValueError(f"bad GR00T condition {cond}")
        stage, rg, blk = m.groups()
        spec.update(stage=stage, region=rg)
        if blk == "textblk":
            spec["blocks"] = list(range(0, 32, 4))
        elif blk == "imgblk":
            spec["blocks"] = list(range(2, 32, 4))
        elif blk:
            spec["blocks"] = [b for b in _range(blk[1:]) if b % 2 == 0]
    return spec


def main() -> None:
    ckpt = next((sys.argv[i + 1] for i, x in enumerate(sys.argv) if x == "--checkpoint"), "")
    if not ckpt.startswith(("molmoact2:", "groot:")):
        sys.exit("--checkpoint molmoact2:libero or groot:libero is required")
    KIND["value"] = ckpt.split(":")[0]
    phase26_patch.cond_spec = cond_spec
    phase26_patch.main()


if __name__ == "__main__":
    main()
