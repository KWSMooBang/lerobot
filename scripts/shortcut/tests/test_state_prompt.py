"""`--state-in-prompt {on,off}` (T041), CPU only.

pi05 sees the robot state only as text in the prompt ('Task: <t>, State: <8 ints>;\\nAction: ').
off sets the checkpoint's Pi05PrepareStateTokenizerProcessorStep.include_state_in_prompt=False
('Task: <t>;\\nAction: '); on must leave the pipeline exactly as loaded (prompts, tokens and actions
bit-identical to a server without the option).

    uv run --extra shortcut-bench pytest scripts/shortcut/tests/test_state_prompt.py -q

The real-checkpoint tests read lerobot/pi05_libero_finetuned from the HF cache and the local PaliGemma
tokenizer (common.load_tokenizer); they are skipped when either is missing. The full-model action test
also needs SC_SLOW_TESTS=1 (pi05 forward on CPU, ~1 min per call).
"""

from __future__ import annotations

import copy
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

SHORTCUT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SHORTCUT), str(SHORTCUT / "serve"), str(SHORTCUT / "parallel")]

from serve.engine import Engine, Loaded, set_state_in_prompt  # noqa: E402

from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep  # noqa: E402
from lerobot.lerobot_types import TransitionKey  # noqa: E402
from lerobot.utils.constants import (  # noqa: E402
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)

CKPT = "lerobot/pi05_libero_finetuned"
TASK = "put the bowl on the plate"


def transition(state: torch.Tensor, tasks: list[str]) -> dict[Any, Any]:
    return {
        TransitionKey.OBSERVATION: {OBS_STATE: state},
        TransitionKey.COMPLEMENTARY_DATA: {"task": list(tasks)},
    }


class StepPre:
    """Minimal pipeline around the real pi05 step (state → prompt text) + a char tokenizer."""

    def __init__(self) -> None:
        self.steps = (Pi05PrepareStateTokenizerProcessorStep(),)

    def __call__(self, batch: dict[str, Any]) -> dict[str, Any]:
        tr = self.steps[0](transition(batch[OBS_STATE], batch["task"]))
        prompts = tr[TransitionKey.COMPLEMENTARY_DATA]["task"]
        n = max(len(p) for p in prompts) + 1
        ids = [[1, *(ord(c) for c in p)] + [0] * (n - 1 - len(p)) for p in prompts]
        mask = [[1] * (len(p) + 1) + [0] * (n - 1 - len(p)) for p in prompts]
        return {
            **batch,
            "prompts": prompts,
            OBS_LANGUAGE_TOKENS: torch.tensor(ids),
            OBS_LANGUAGE_ATTENTION_MASK: torch.tensor(mask, dtype=torch.bool),
        }

    def reset(self) -> None:
        pass


class PromptPolicy(torch.nn.Module):
    """Actions depend on every prompt token (so a changed prompt changes the actions)."""

    def __init__(self) -> None:
        super().__init__()
        self.config = type("C", (), {"chunk_size": 4, "image_features": {}, "n_obs_steps": 1})()
        self.emb = torch.nn.Embedding(256, 7)

    def predict_action_chunk(self, batch: dict[str, Any], *, noise: torch.Tensor | None = None) -> torch.Tensor:
        tok = batch[OBS_LANGUAGE_TOKENS].clamp(max=255)
        h = (self.emb(tok) * batch[OBS_LANGUAGE_ATTENTION_MASK][..., None]).sum(1)
        return h[:, None].repeat(1, 4, 1) + (0 if noise is None else noise[..., :7])


def obs(k: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(k)
    return {
        "image": rng.integers(0, 255, (32, 32, 3), dtype=np.uint8),
        "image2": rng.integers(0, 255, (32, 32, 3), dtype=np.uint8),
        "state": rng.uniform(-1, 1, size=8).astype(np.float32),
    }


def engine(pre: Any, policy: Any) -> Engine:
    loaded = Loaded(policy, pre, lambda a: a, lambda d: {ACTION: d[ACTION]}, {"env_observation_hw": [32, 32]}, "t")
    return Engine(loaded, "cpu", 4, 1, {}, image_map={"image": "img", "image2": "img2"})


# ---------------------------------------------------------------- the step itself


def test_off_prompt_has_no_state() -> None:
    pre = StepPre()
    assert set_state_in_prompt(pre, False) is False
    st = torch.tensor(np.stack([obs(k)["state"] for k in range(3)]))
    out = pre({OBS_STATE: st, "task": [TASK, "open_the\nmiddle drawer ", TASK]})
    assert out["prompts"] == [
        f"Task: {TASK};\nAction: ",
        "Task: open the middle drawer;\nAction: ",
        f"Task: {TASK};\nAction: ",
    ]
    assert all("State" not in p for p in out["prompts"])


def test_on_leaves_pipeline_untouched() -> None:
    pre = StepPre()
    before = copy.deepcopy(vars(pre.steps[0]))
    assert set_state_in_prompt(pre, True) is True
    assert vars(pre.steps[0]) == before
    st = torch.tensor(obs(0)["state"])[None]
    p = pre({OBS_STATE: st, "task": [TASK]})["prompts"][0]
    assert p.startswith(f"Task: {TASK}, State: ") and p.endswith(";\nAction: ")
    assert len(p[len(f"Task: {TASK}, State: ") : -len(";\nAction: ")].split()) == 8
    # a checkpoint that already leaves the state out (e.g. use_proprioceptive_memory) stays that way under on
    pre.steps[0].include_state_in_prompt = False
    assert set_state_in_prompt(pre, True) is False and pre.steps[0].include_state_in_prompt is False


def test_policy_without_the_step() -> None:
    class NoStep:
        steps = ()

    assert set_state_in_prompt(NoStep(), True) is None
    with pytest.raises(SystemExit, match="state-in-prompt off"):
        set_state_in_prompt(NoStep(), False)


def test_engine_actions_on_identical_off_differs() -> None:
    torch.manual_seed(0)
    policy = PromptPolicy().eval()
    ref_pre, on_pre, off_pre = StepPre(), StepPre(), StepPre()
    set_state_in_prompt(on_pre, True)
    set_state_in_prompt(off_pre, False)
    acts = {}
    for name, pre in (("ref", ref_pre), ("on", on_pre), ("off", off_pre)):
        eng = engine(pre, policy)
        eng.reset("e", 7, TASK)
        acts[name] = [eng.infer_one("e", obs(k), TASK, False) for k in range(4)]
    for a, b in zip(acts["ref"], acts["on"], strict=True):
        assert np.array_equal(a, b)
    assert not any(np.array_equal(a, b) for a, b in zip(acts["ref"], acts["off"], strict=True))


# ---------------------------------------------------------------- real checkpoint (cached)


def _real_pre() -> Any:
    try:
        from huggingface_hub import hf_hub_download

        hf_hub_download(CKPT, "config.json", local_files_only=True)
        hf_hub_download(CKPT, "policy_preprocessor.json", local_files_only=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"{CKPT} not in the HF cache: {e}")
    import common

    if not any((Path(d) / "tokenizer.model").exists() for d in (common.TOKENIZER_DIR, common.USER_TOKENIZER_DIR)):
        pytest.skip("no local PaliGemma tokenizer")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import lerobot.policies  # noqa: F401
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies import make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(CKPT)
    pre, _post = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=CKPT,
        preprocessor_overrides={
            "device_processor": {"device": "cpu"},
            "rename_observations_processor": {"rename_map": {}},
            "tokenizer_processor": {"tokenizer": common.load_tokenizer()},
        },
    )
    return pre


def _wire_batch(k: int, task: str) -> dict[str, Any]:
    o = obs(k)
    to_img = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None].float() / 255  # noqa: E731
    return {
        "observation.images.image": to_img(o["image"]),
        "observation.images.image2": to_img(o["image2"]),
        OBS_STATE: torch.from_numpy(o["state"])[None],
        "task": [task],
    }


def _decode(pre: Any, out: dict[str, Any]) -> str:
    from activations import find_tokenizer

    ids = out[OBS_LANGUAGE_TOKENS][0][out[OBS_LANGUAGE_ATTENTION_MASK][0].bool()].tolist()
    return find_tokenizer(pre).decode(ids, skip_special_tokens=True)


def test_real_checkpoint_prompts() -> None:
    ref = _real_pre()
    on, off = _real_pre(), _real_pre()
    assert set_state_in_prompt(on, True) is True
    assert set_state_in_prompt(off, False) is False
    for k in range(3):
        r, o, f = (p(_wire_batch(k, TASK)) for p in (ref, on, off))
        for key in (OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK, OBS_STATE):
            assert torch.equal(r[key], o[key])  # on: bit-identical tokens and normalized state
        assert "State:" in _decode(ref, r)
        assert _decode(off, f) == f"Task: {TASK};\nAction: "
        # tokens are left-aligned: the off prompt = the on prompt's 'Task: <t>' + ';\nAction: ' tokens
        n_off = int(f[OBS_LANGUAGE_ATTENTION_MASK][0].sum())
        assert n_off < int(r[OBS_LANGUAGE_ATTENTION_MASK][0].sum())
        from activations import lang_segments

        ids = f[OBS_LANGUAGE_TOKENS][0][:n_off].tolist()
        seg = lang_segments(find_tok(off), ids)
        assert 4 not in seg and 3 in seg  # no state segment, task present


def find_tok(pre: Any) -> Any:
    from activations import find_tokenizer

    return find_tokenizer(pre)


@pytest.mark.skipif(os.environ.get("SC_SLOW_TESTS") != "1", reason="pi05 on CPU: set SC_SLOW_TESTS=1")
def test_real_checkpoint_actions_on_identical() -> None:
    """Full pi05lib on CPU through the server Engine: on = untouched pipeline, bit-identical actions."""
    _real_pre()  # skip checks
    from engine import load_any

    loaded = load_any(CKPT, None, "libero_goal", 10, "cpu")
    acts = {}
    for name in ("ref", "on", "off"):
        if name != "ref":
            set_state_in_prompt(loaded.pre, name == "on")
        eng = Engine(loaded, "cpu", 10, 1, {})
        eng.reset("e", 7, TASK)
        acts[name] = [eng.infer_one("e", {**obs(k), "image": obs(k)["image"]}, TASK, False) for k in range(2)]
    for a, b in zip(acts["ref"], acts["on"], strict=True):
        assert np.array_equal(a, b)
    assert not np.array_equal(acts["ref"][0], acts["off"][0])
