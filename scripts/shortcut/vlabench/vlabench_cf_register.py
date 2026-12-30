"""ContrastFlow attention-sink ("register") masks for the official π0.5 VLABench checkpoint (3 cameras).

ContrastFlow (kvmask/baseline_hooks.py) removes per-camera register positions before its top-rho selection. The released
masks are for LIBERO's two cameras, so for VLABench they are rebuilt with the procedure of ContrastFlow's
scripts/build_register_cache.py: per task (the 10 track-1 tasks, episode 0) 4 frames 5 control steps apart (= the
policy's replan stride, the scene advanced by the policy itself), each frame giving the prompt-token -> prefix attention
of all 18 VLM layers (mean over heads and prompt tokens); a position is a register if it spikes (> 3x its 8-neighbour
mean) in >= half of the (frame, layer) samples (contrastflow.sinks.register_masks_from_entries, here for cameras 0-2).

  python vlabench_cf_register.py --gpu 5 --out /data3/woosung/ext/cf_register_vlabench.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "kvmask"))
import vlabench_common as vc  # noqa: E402

N_IMG_TOK, N_CAM = 256, 3


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--frames", type=int, default=4)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()

    from baseline_hooks import _cf_modules, query_positions
    from transformers.models.gemma.modeling_gemma import apply_rotary_pos_emb
    from vlabench_policy import CHUNK, REPLAN, VLABenchPi05, model_state

    sinks = _cf_modules()
    pol = VLABenchPi05()
    lm = pol.policy.model.paligemma_with_expert.paligemma.model.language_model
    st: dict = {"on": False, "maps": []}

    def hook(m, args, kwargs):  # prompt-token -> prefix attention of the prefix pass (same math as baseline_hooks)
        if not st["on"]:
            return
        hs = args[0] if args else kwargs["hidden_states"]
        q = m.q_proj(hs).view(*hs.shape[:-1], -1, m.head_dim).transpose(1, 2)
        k = m.k_proj(hs).view(*hs.shape[:-1], -1, m.head_dim).transpose(1, 2)
        cos, sin = kwargs["position_embeddings"]
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        k = k.repeat_interleave(q.shape[1] // k.shape[1], 1)
        logits = (q.float() @ k.float().transpose(-1, -2)) * m.scaling + kwargs["attention_mask"].float()
        att = logits.softmax(-1)[0]  # (H, P, P)
        st["maps"].append(att[:, st["q"], :].mean((0, 1)).cpu())  # (P,)

    for L in lm.layers:
        L.self_attn.register_forward_pre_hook(hook, with_kwargs=True)

    cfgs = vc.track_configs("track_1_in_distribution")
    samples = []  # one (P,) heat per (frame, layer)
    for task in vc.TASKS:
        cfg = cfgs[task][0]
        env = vc.make_env(task, cfg)
        try:
            text = vc.instruction(cfg)
            robot_frame = np.asarray(env.get_robot_frame_position(), dtype=np.float64)
            for f in range(a.frames):
                imgs, ee = vc.observe(env)
                b = pol.batch(imgs, text)
                tok, msk = b["observation.language.tokens"][0].cpu(), b["observation.language.attention_mask"][0].cpu()
                st["q"] = query_positions(tok, msk, N_CAM * N_IMG_TOK)
                st["maps"], st["on"] = [], True
                g = torch.Generator().manual_seed(a.seed * 10**6 + 100 * vc.TASKS.index(task) + f)
                plan = list(pol.act(imgs, model_state(ee), text, noise=torch.randn(1, CHUNK, 32, generator=g))[0][:REPLAN])
                st["on"] = False
                maps = st["maps"][:len(lm.layers)]  # the prefix pass (the expert's steps do not run the VLM layers)
                assert len(maps) == len(lm.layers), len(st["maps"])
                samples.extend(maps)
                for act in plan:
                    vc.step(env, act, robot_frame)
            print(f"[reg] {task}: {a.frames} frames", flush=True)
        finally:
            env.close()

    masks = {}
    for cam in range(N_CAM):
        s, e = cam * N_IMG_TOK, (cam + 1) * N_IMG_TOK
        freq = torch.zeros(16, 16)
        for h in samples:
            g = h[s:e].reshape(16, 16).float()
            freq += (g > 3.0 * sinks._neighbour_mean(g).clamp_min(1e-12)).float()
        masks[cam] = (freq / len(samples)) >= 0.5
    torch.save({"register_masks": masks, "suite": "vlabench_track_1", "n_frames": len(samples) // len(lm.layers)}, a.out)
    print(f"[reg] saved -> {a.out}; register positions per camera: {[int(m.sum()) for m in masks.values()]}", flush=True)


if __name__ == "__main__":
    main()
