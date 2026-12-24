# Copied from the VLA-MI session's scripts/shortcut/other_models/lerobot_eval_libero.py (branch lab/vla-mi, T096/T097) for the model-agnostic guidance.
"""lerobot-eval with this project's LIBERO setup (EGL pinning, LIBERO config without the input() prompt,
fixed init states/assets), an optional local GR00T processor (SC_GROOT_PROC) and a settable num_steps_wait (SC_STEPS_WAIT, default 50 as MolmoAct2 recommends).

Usage: python lerobot_eval_libero.py <lerobot-eval args>
"""

import inspect
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402,F401  (pins MUJOCO_EGL_DEVICE_ID)

common.ensure_libero_config()

from lerobot.envs import libero as lib  # noqa: E402

_wait = int(os.environ.get("SC_STEPS_WAIT", "50"))
_init = lib.LiberoEnv.__init__
assert "num_steps_wait" in inspect.signature(_init).parameters


def _patched(self, *a, **kw):
    kw.setdefault("num_steps_wait", _wait)
    _init(self, *a, **kw)


lib.LiberoEnv.__init__ = _patched
print(f"[sc] LIBERO num_steps_wait={_wait} config={os.environ['LIBERO_CONFIG_PATH']}", flush=True)

# GR00T N1.7: its tokenizer/image processor live in the gated nvidia/Cosmos-Reason2-2B repo. SC_GROOT_PROC
# names a local copy of the same Qwen3-VL-2B processor files to build it from instead.
if os.environ.get("SC_GROOT_PROC"):
    from lerobot.policies.groot import processor_groot as pg

    _build = pg._build_n1_7_processor

    def _build_local(model_name, *a, **kw):
        return _build(os.environ["SC_GROOT_PROC"], *a, **kw)

    pg._build_n1_7_processor = _build_local

    # The checkpoint's processor_config sets use_relative_action=true globally, but every libero_sim action
    # key is rep ABSOLUTE, so per-step decoding is exact; drop the flag when no action key is relative.
    _decode = pg.GrootN17ActionDecodeStep.__call__

    def _decode_abs(self, transition):
        if self.use_relative_action and self.modality_config is not None:
            cfgs = self.modality_config.get("action", {}).get("action_configs", [])
            if not any(str(pg.config_value(c.get("rep"))).lower() == "relative" for c in cfgs if isinstance(c, dict)):
                self.use_relative_action = False
        return _decode(self, transition)

    pg.GrootN17ActionDecodeStep.__call__ = _decode_abs
    print(f"[sc] GR00T processor from {os.environ['SC_GROOT_PROC']}", flush=True)

from lerobot.scripts.lerobot_eval import main  # noqa: E402

if __name__ == "__main__":
    main()
