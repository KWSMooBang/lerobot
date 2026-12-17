"""T089: VLABench/pi05-primitive-10task (openpi JAX/Orbax) -> openpi-PyTorch safetensors.

Runs in the upstream openpi env (215abfb), not the lerobot venv:

    cd /data0/woosung/envs/openpi && .venv/bin/python <repo>/scripts/shortcut/vlabench/vlabench_convert.py \
        --ckpt /data0/woosung/vlabench_pi05/ckpt --out /data0/woosung/vlabench_pi05/torch

The model code of the VLABench openpi fork (Shiduo-zh/openpi@pi05) equals upstream except a training-only
stop-gradient, so upstream's slicing functions (examples/convert_jax_model_to_pytorch.py) apply unchanged.
The train config is pi05_ft_vlabench_primitive: Pi0Config(pi05=True, action_horizon=10,
discrete_state_input=False, paligemma_variant="gemma_2b").

Unlike upstream's convert_pi0_checkpoint we do not instantiate PI0Pytorch (strict=False there hides missing
keys); we save the sliced dict as is and compare its key set and shapes against the RLinf CALVIN pi05
checkpoint, which lerobot's PI05Policy._convert_openpi_state_dict already maps without gaps.
"""

import argparse
import importlib.util
import json
import pathlib
import shutil
import sys

import numpy as np
import safetensors.torch
import torch

OPENPI = pathlib.Path("/data0/woosung/envs/openpi")
REF = (
    "/cache/huggingface/hub/models--RLinf--RLinf-Pi05-CALVIN-ABC-D-SFT/snapshots/"
    "ffe18938a37d3855c9ff50d6220d39bcd6434f15/model.safetensors"
)


def load_converter():
    spec = importlib.util.spec_from_file_location("cvt", OPENPI / "examples/convert_jax_model_to_pytorch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", default="VLABench/pi05-primitive-10task")  # T090: also gs://…/pi05_libero
    ap.add_argument("--train-config", default="pi05_ft_vlabench_primitive")
    a = ap.parse_args()

    import openpi.models.gemma
    import openpi.models.pi0_config

    cvt = load_converter()
    cfg = openpi.models.pi0_config.Pi0Config(
        pi05=True, action_horizon=10, discrete_state_input=False, paligemma_variant="gemma_2b"
    )
    init = cvt.slice_initial_orbax_checkpoint(checkpoint_dir=a.ckpt, restore_precision="float32")

    proj = {}
    for key in ["action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"]:
        k, b = init["projection_params"][key]["kernel"], init["projection_params"][key]["bias"]
        k, b = (k["value"], b["value"]) if isinstance(k, dict) else (k, b)
        proj[f"{key}.weight"] = torch.from_numpy(np.array(k)).T
        proj[f"{key}.bias"] = torch.from_numpy(np.array(b))

    class PaliGemmaConfig:  # same numbers as upstream convert_pi0_checkpoint
        vision_config = type(
            "v",
            (),
            dict(
                hidden_size=1152,
                num_hidden_layers=27,
                num_attention_heads=16,
                intermediate_size=4304,
                patch_size=14,
                projection_dim=2048,
            ),
        )()
        text_config = type(
            "t",
            (),
            dict(hidden_size=2048, num_hidden_layers=18, num_attention_heads=8, head_dim=256, intermediate_size=16384),
        )()

    pg, expert = cvt.slice_paligemma_state_dict(init["paligemma_params"], PaliGemmaConfig())
    gm = cvt.slice_gemma_state_dict(
        expert, openpi.models.gemma.get_config("gemma_300m"), num_expert=1, checkpoint_dir=a.ckpt, pi05=True
    )
    sd = {k: v.contiguous().to(torch.float32) for k, v in {**pg, **gm, **proj}.items()}

    ref = safetensors.torch.load_file(REF, device="cpu")
    # PaliGemma's lm_head is tied to embed_tokens; safetensors.save_model (used for the RLinf file) keeps the
    # lm_head name of the shared tensor, so store it under that name. The expert's lm_head is not in the JAX
    # params at all (the expert has no output head; lerobot drops that key when loading).
    emb = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
    sd["paligemma_with_expert.paligemma.lm_head.weight"] = sd.pop(emb)
    ref.pop("paligemma_with_expert.gemma_expert.lm_head.weight")
    missing = sorted(set(ref) - set(sd))
    extra = sorted(set(sd) - set(ref))
    bad = sorted(k for k in set(ref) & set(sd) if tuple(ref[k].shape) != tuple(sd[k].shape))
    print(f"keys: ours {len(sd)} ref {len(ref)} missing {len(missing)} extra {len(extra)} shape-mismatch {len(bad)}")
    for k in missing[:20]:
        print("  missing", k, tuple(ref[k].shape))
    for k in extra[:20]:
        print("  extra", k, tuple(sd[k].shape))
    for k in bad[:20]:
        print("  shape", k, tuple(ref[k].shape), tuple(sd[k].shape))
    if missing or bad:
        sys.exit("key/shape mismatch vs RLinf reference")
    sd = {k: v for k, v in sd.items() if k in ref}

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    safetensors.torch.save_file(sd, out / "model.safetensors")
    assets = pathlib.Path(a.ckpt) / "assets"
    if assets.exists():
        shutil.copytree(assets, out / "assets", dirs_exist_ok=True)
    (out / "config.json").write_text(
        json.dumps(
            dict(
                source=a.source,
                train_config=a.train_config,
                pi05=True,
                action_dim=32,
                action_horizon=10,
                discrete_state_input=False,
                precision="float32",
                n_keys=len(sd),
            ),
            indent=2,
        )
    )
    print("saved", out)


if __name__ == "__main__":
    main()
