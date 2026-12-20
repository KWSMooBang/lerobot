"""LIBERO-Plus inside the main lerobot venv (SC_LIBERO_PLUS=1): run_eval.py runs Plus variants in-process with
lerobot's own `LiberoEnv(is_libero_plus=True)`, so the policy loaders (incl. openpi:pi05_libero), patch / knockout
hooks and perturb.py work unchanged — no policy server, no second venv (bench/libero_plus is the server path, T012).

Install (once, /data3/woosung/envs/libero_plus = $SC_LIBERO_PLUS_ROOT):
  LIBERO-plus/   git clone of LIBERO-plus @ 4976dc3 + assets (9.5 GB) with bench/render_fix.py applied (T009 fix)
  site/          the fork's extra deps the main venv lacks (scikit-image, gym, gym-notices, Wand, tifffile,
                 lazy_loader), `uv pip install --target site --no-deps`
  libero_config/config.yaml   paths into LIBERO-plus/libero/libero (non-interactive import)
ImageMagick (libMagickWand) is not installed on this machine: Wand is stubbed, so the motion-blur noise variants
(noise 1–10) raise on reset and are left out of `select` (as in T012).

The main venv also has hf-libero (a regular `libero` package, found before any path entry), so bootstrap() puts a
namespace module for the fork into sys.modules before anything imports `libero`.

Task ids in Plus mode: run_eval's --tasks are indices into the Plus suite (= task_classification id − 1, 2402–2591
per suite; the 10 original tasks are not among them). `none` (the original task in the Plus env) is not a Plus
task: run the clean baseline with the normal env (same assets up to the fork's additions, same fix).

CLI:  python libero_plus_inproc.py select --suite libero_goal --dims camera,robot --n 6 [--tasks 0-9] [--seed 0]
      → comma list of Plus task ids for run_eval --tasks (stratified over difficulty levels, registry.select)
      python libero_plus_inproc.py describe --suite libero_goal --ids 12,345   (variant records)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

ROOT = Path(os.environ.get("SC_LIBERO_PLUS_ROOT", "/data3/woosung/envs/libero_plus"))
SRC = ROOT / "LIBERO-plus"
SHA = "4976dc3"
DIMS = ("language", "layout", "camera", "robot", "lighting", "texture", "noise")


def enabled() -> bool:
    return os.environ.get("SC_LIBERO_PLUS", "0") == "1"


_BOOTED: dict[str, Any] = {}


def bootstrap() -> dict[str, Any]:
    """Make `import libero` resolve to the fork, point it at its config, stub Wand if needed, and patch lerobot's
    init-state loader with the T009 lifts. Idempotent; must run before anything imports `libero`."""
    if _BOOTED:
        return _BOOTED
    mod = sys.modules.get("libero")
    if mod is not None and str(SRC) not in str(getattr(mod, "__path__", "")):
        raise AssertionError(f"`libero` already imported from {mod.__path__}: bootstrap before importing it")
    assert (SRC / "libero" / "libero" / "assets").is_dir(), f"LIBERO-Plus not installed under {ROOT}"
    os.environ["LIBERO_CONFIG_PATH"] = str(ROOT / "libero_config")
    if str(ROOT / "site") not in sys.path:
        sys.path.insert(0, str(ROOT / "site"))
    ns = types.ModuleType("libero")
    ns.__path__ = [str(SRC / "libero")]  # type: ignore[attr-defined]
    sys.modules["libero"] = ns
    try:
        import wand.image  # noqa: F401

        has_wand = True
    except ImportError:
        from bench.libero_plus.lp_env import _stub_wand

        _stub_wand()
        has_wand = False
    import numpy as np

    if "float_" not in np.__dict__:  # the fork's fog noise (env_wrapper.plasma_fractal) uses np.float_ (NumPy < 2)
        np.float_ = np.float64  # type: ignore[attr-defined]
    import libero.libero as ll

    assert Path(ll.__file__).is_relative_to(SRC), ll.__file__
    _patch_init_states()
    _BOOTED.update(wand=has_wand, src=str(SRC), sha=SHA, fix=fix_tag())
    return _BOOTED


def fix_tag() -> str:
    from bench.render_fix import fix_tag as tag

    return tag(SRC / "libero" / "libero" / "assets")


def env_tag() -> str:
    """Stands in for common.libero_env_tag() in Plus mode (run identity / run_meta)."""
    return f"plus-{SHA}/{fix_tag()}"


def _patch_init_states() -> None:
    """lerobot get_task_init_states(is_libero_plus=True) + the T009 lifts (L10 LIVING_ROOM_SCENE1/2 originals only)."""
    import lerobot.envs.libero as le

    if getattr(le.get_task_init_states, "_sc_plus", False):
        return
    orig = le.get_task_init_states

    def wrapped(task_suite: Any, i: int, is_libero_plus: bool = False) -> Any:
        states = orig(task_suite, i, is_libero_plus=is_libero_plus)
        if not is_libero_plus or fix_tag() == "raw":
            return states
        name = task_suite.tasks[i].name
        if "_add_" in name or "_level" in name:
            return states
        from bench.render_fix import patch_init_states

        stem = le._LIBERO_PERTURBATION_SUFFIX_RE.sub("", name)
        states, _ = patch_init_states(f"{task_suite.tasks[i].problem_folder}/{stem}.pruned_init", states)
        return states

    wrapped._sc_plus = True  # type: ignore[attr-defined]
    le.get_task_init_states = wrapped


def instruction(suite: str, name: str) -> str:
    """The instruction without the file-name suffix (T012 `instruction: clean`): the rewritten sentence for language
    variants (the fork's grab_language_from_filename reads it from the BDDL), the original task's instruction for
    every other axis. (The fork's own rule appends the suffix, e.g. "... view 0 0 100 2 354 initstate 0", which
    upstream evaluation feeds the policy; that would mix a language change into every axis.)"""
    bootstrap()
    from bench.libero_plus.registry import ORIGINAL_TASKS, language_from_name

    v = _by_name(suite).get(name)
    if v is None or v.dimension != "language":
        if v is None and name not in ORIGINAL_TASKS[suite]:
            raise KeyError(f"{suite}: {name!r} is neither a registered variant nor an original task")
        return language_from_name(ORIGINAL_TASKS[suite][v.task_id] if v is not None else name)
    from libero.libero.benchmark import grab_language_from_filename

    return str(grab_language_from_filename(suite, name + ".bddl"))


_BY_NAME: dict[str, dict[str, Any]] = {}


def _by_name(suite: str) -> dict[str, Any]:
    if suite not in _BY_NAME:
        _BY_NAME[suite] = {v.name: v for v in variants(suite)}
    return _BY_NAME[suite]


def variants(suite: str) -> list[Any]:
    from bench.libero_plus.registry import load_variants

    return load_variants(SRC, suite)


def variant_record(suite: str, index: int) -> dict[str, Any]:
    v = next(x for x in variants(suite) if x.index == index)
    return {"plus_index": v.index, "plus_name": v.name, "orig_task_id": v.task_id, **v.perturbation(),
            "params": v.params}


def select_ids(suite: str, dims: list[str], n: int | str, tasks: list[int], seed: int, wand: bool) -> list[int]:
    from bench.libero_plus.registry import motion_blur, select

    vs = [v for v in variants(suite) if wand or not motion_blur(v)]
    ids: list[int] = []
    for d in dims:
        for picked in select(vs, dimension=d, tasks=tasks, n=n, seed=seed).values():
            ids += [v.index for v in picked]
    return ids


def _parse_range(s: str) -> list[int]:
    out: list[int] = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "describe"])
    ap.add_argument("--suite", required=True)
    ap.add_argument("--dims", default=",".join(DIMS))
    ap.add_argument("--n", default="6", help="variants per (original task, axis), or 'all'")
    ap.add_argument("--tasks", default="0-9", help="original task ids")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wand", action="store_true", help="keep motion-blur variants (needs libMagickWand)")
    ap.add_argument("--ids", default="")
    a = ap.parse_args()
    if a.cmd == "select":
        n: int | str = a.n if a.n == "all" else int(a.n)
        print(",".join(map(str, select_ids(a.suite, a.dims.split(","), n, _parse_range(a.tasks), a.seed, a.wand))))
    else:
        for i in _parse_range(a.ids):
            print(json.dumps(variant_record(a.suite, i)))


if __name__ == "__main__":
    main()
