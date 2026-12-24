"""Model-agnostic KV-masking guidance: one spec (kvmask/guide_any/core.py) on any supported VLA policy.

  attach_any(policy, spec) -> GuideEngine        (policy.config.type in ADAPTERS; π0 / π0.5: kvmask/guide_hooks.py)
  guide_any_from_env(policy, raw)                SC_GUIDE='<json or path>', SC_GUIDE_LOG=<path> (stats at exit)
"""

from __future__ import annotations

import atexit
import json
import os
from pathlib import Path
from typing import Any

from .adapters import ADAPTERS
from .core import GuideEngine


def attach_any(policy: Any, spec: dict[str, Any]) -> GuideEngine:
    ptype = policy.config.type
    if ptype not in ADAPTERS:
        raise SystemExit(f"KV-masking guidance: no adapter for policy type {ptype!r} (have {sorted(ADAPTERS)}; "
                         "pi0 / pi05 use kvmask/guide_hooks.py)")
    if spec.get("cag") or any("prefix" in t for t in spec.get("terms", [])):
        raise SystemExit("guide_any: CAG and prefix (PSG v_g) terms are π0.5-only for now (guide_hooks.py)")
    return ADAPTERS[ptype](policy, spec)


def guide_any_from_env(policy: Any, raw: str) -> dict[str, Any]:
    spec = json.loads(Path(raw).read_text() if os.path.isfile(raw) else raw)
    eng = attach_any(policy, spec)
    if log := os.environ.get("SC_GUIDE_LOG"):
        atexit.register(lambda: Path(log).write_text(json.dumps({"spec": spec, "sites": [str(s) for s in eng.sites],
                                                                 "stats": dict(eng.stats)}, indent=1)))
    return {"guide": spec, "guide_sites": len(eng.sites)}
