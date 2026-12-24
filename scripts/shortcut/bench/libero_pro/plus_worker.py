"""The libero_pro worker on LIBERO-Plus (PSG's `PL` block, `psg_block_plus` adapter), in the LIBERO-PRO venv.

There is no separate LIBERO-Plus server venv here: the Plus install at $SC_LIBERO_PLUS_ROOT (default
/data3/woosung/envs/libero_plus, see scripts/shortcut/libero_plus_inproc.py) is the fork's source + assets
(LIBERO-plus/ @ 4976dc3, T009 render fix applied), its extra deps (site/: gym, scikit-image, Wand, ...) and a
non-interactive libero_config. Before anything imports `libero`, this wrapper

  - points LIBERO_CONFIG_PATH at that config and LIBERO_PRO_ROOT at the fork's libero/libero (render-fix tag),
  - puts site/ on sys.path and makes `libero` a namespace module on the fork (the PRO venv has its own libero),
  - stubs Wand when libMagickWand is missing (only motion-blur noise needs it; layout never does),
  - restores np.float_ for the fork's NumPy<2 code,
  - makes 1-D init files (Plus `libero_newobj/` layouts store one state) 2-D,

then runs the libero_pro worker unchanged (same records, Reach fields, settle, delta control, predicate stop).
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from typing import Any

SHORTCUT = Path(__file__).resolve().parents[2]
if str(SHORTCUT) not in sys.path:
    sys.path.insert(0, str(SHORTCUT))

PLUS_ROOT = Path(os.environ.get("SC_LIBERO_PLUS_ROOT", "/data3/woosung/envs/libero_plus"))
SRC = PLUS_ROOT / "LIBERO-plus"


def bootstrap() -> None:
    mod = sys.modules.get("libero")
    if mod is not None and str(SRC) not in str(getattr(mod, "__path__", "")):
        raise AssertionError(f"`libero` already imported from {getattr(mod, '__path__', '?')}")
    assert (SRC / "libero" / "libero" / "assets").is_dir(), f"LIBERO-Plus not installed under {PLUS_ROOT}"
    os.environ["LIBERO_CONFIG_PATH"] = str(PLUS_ROOT / "libero_config")
    os.environ["LIBERO_PRO_ROOT"] = str(SRC / "libero" / "libero")
    if str(PLUS_ROOT / "site") not in sys.path:
        sys.path.insert(0, str(PLUS_ROOT / "site"))
    ns = types.ModuleType("libero")
    ns.__path__ = [str(SRC / "libero")]  # type: ignore[attr-defined]
    sys.modules["libero"] = ns
    try:
        import wand.image  # noqa: F401
    except ImportError:
        from bench.libero_plus.lp_env import _stub_wand

        _stub_wand()
    import numpy as np

    if "float_" not in np.__dict__:
        np.float_ = np.float64  # type: ignore[attr-defined]

    from bench.libero_pro import catalog, sim

    load = catalog.load_init_states

    def load_2d(path: str | Path) -> Any:
        a = load(path)
        return a.reshape(1, -1) if a.ndim == 1 else a

    catalog.load_init_states = load_2d  # type: ignore[assignment]
    sim.load_init_states = load_2d  # type: ignore[assignment]


if __name__ == "__main__":
    bootstrap()
    import libero.libero as ll

    assert Path(ll.__file__).is_relative_to(SRC), ll.__file__
    from bench.core.worker import run_worker
    from bench.libero_pro.worker import run_unit

    run_worker(run_unit)
