import random, sys, torch
sys.path.insert(0, "scripts/shortcut/vpd"); sys.path.insert(0, "scripts/shortcut")
import pi05_vpd as pv, train as tr
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
policy, pre = tr.load_policy("cuda"); m = policy.model
ds = tr.build_dataset(50); _, ev = tr.split_indices(ds, 0.1, 0)
batch = next(tr.loader(ds, sorted(random.Random(0).sample(ev, 2)), 2, 0, 0, shuffle=False)); obs = pre(batch); c = policy.config
noise, t = pv.per_sample_noise_time(batch["episode_index"].tolist(), batch["frame_index"].tolist(), (50, 32), 0, c.time_sampling_beta_alpha, c.time_sampling_beta_beta, c.time_sampling_scale, c.time_sampling_offset)
noise, t = noise.cuda(), t.cuda()
def fwd():
    got = {}; h = m.action_out_proj.register_forward_hook(lambda mod, i, o: got.__setitem__("v", o.detach()))
    im, imm = policy._preprocess_images(obs)
    with torch.no_grad(): m.forward(im, imm, obs[OBS_LANGUAGE_TOKENS], obs[OBS_LANGUAGE_ATTENTION_MASK], policy.prepare_action(obs), noise, t)
    h.remove(); return got["v"][..., :7].float()
print("trainable before:", sum(p.requires_grad for p in m.parameters()), "of", sum(1 for _ in m.parameters()))
v0 = fwd(); v1 = fwd()
for p in m.parameters(): p.requires_grad_(False)
v2 = fwd()
print("repeat", torch.equal(v0, v1), "frozen", torch.equal(v0, v2), float((v2 - v0).abs().max()), "|v| max", float(v0.abs().max()))
