"""CPU checks for T040 sc-vpd (VPD on π0.5 attention):

    .venv312/bin/python -m pytest scripts/shortcut/tests/test_vpd.py -q

The port (`scripts/shortcut/vpd/pi05_vpd.py`) is checked against the vendored reference
(`scripts/shortcut/vpd/nano_param_decomp_run.py`) on a tiny Gemma-like joint stack: two PiGemma decoders (VLM
without, expert with adaRMS) run through lerobot's own `compute_layer_complete`, 8 query heads, 1 KV head.
The real-model checks (pi05lib, bf16) are in `scripts/shortcut/vpd/stage0_exactness.py`.
"""

import sys
from pathlib import Path

import pytest
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vpd"))

import nano_param_decomp_run as ref  # noqa: E402
import pi05_vpd as pv  # noqa: E402

from lerobot.policies.common.vla_utils import make_att_2d_masks, prepare_attention_masks_4d  # noqa: E402
from lerobot.policies.pi_gemma import PiGemmaForCausalLM  # noqa: E402

transformers = pytest.importorskip("transformers")


# ---------------------------------------------------------------------------- tiny joint stack
def _gemma(width: int, depth: int, adarms: bool, dtype: torch.dtype) -> PiGemmaForCausalLM:
    cfg = transformers.CONFIG_MAPPING["gemma"](
        head_dim=16,
        hidden_size=width,
        intermediate_size=2 * width,
        num_attention_heads=8,
        num_hidden_layers=depth,
        num_key_value_heads=1,
        vocab_size=32,
        hidden_activation="gelu_pytorch_tanh",
        use_adarms=adarms,
        adarms_cond_dim=width if adarms else None,
    )
    m = PiGemmaForCausalLM(cfg)
    with torch.no_grad():  # adaRMS modulation is zero-initialised; give it something to do
        for p in m.parameters():
            p.add_(0.02 * torch.randn_like(p))
    return m.to(dtype)


class TinyJoint(nn.Module):
    """Same module paths under `paligemma_with_expert` as PI05Pytorch, so `module_specs` works unchanged."""

    def __init__(self, depth: int = 4, dtype: torch.dtype = torch.float32, chunk: int = 6):
        super().__init__()
        vlm = _gemma(64, depth, False, dtype)
        ae = _gemma(32, depth, True, dtype)
        self.paligemma_with_expert = nn.Module()
        self.paligemma_with_expert.paligemma = nn.Module()
        self.paligemma_with_expert.paligemma.model = nn.Module()
        self.paligemma_with_expert.paligemma.model.language_model = vlm.model
        self.paligemma_with_expert.gemma_expert = ae
        self.action_out_proj = nn.Linear(32, 5)
        self.chunk = chunk

    def stack(self) -> pv.JointStack:
        pwe = self.paligemma_with_expert
        return pv.JointStack(
            pg_layers=pwe.paligemma.model.language_model.layers,
            ae_layers=pwe.gemma_expert.model.layers,
            rotary_emb=pwe.paligemma.model.language_model.rotary_emb,
            ae_norm=pwe.gemma_expert.model.norm,
            out_proj=self.action_out_proj,
            chunk=self.chunk,
            action_dim=3,
        )


def tiny_cache(stack: pv.JointStack, B: int = 2, Sp: int = 10, dtype=torch.float32, start: int = 0, seed: int = 0) -> pv.StepCache:
    g = torch.Generator().manual_seed(seed)
    prefix = torch.randn(B, Sp, 64, generator=g).to(dtype)
    suffix = torch.randn(B, stack.chunk, 32, generator=g).to(dtype)
    adarms = torch.randn(B, 32, generator=g).to(dtype)
    prefix_pad = torch.ones(B, Sp, dtype=torch.bool)
    prefix_pad[0, -3:] = False  # padding in sample 0
    suffix_pad = torch.ones(B, stack.chunk, dtype=torch.bool)
    pad = torch.cat([prefix_pad, suffix_pad], 1)
    att = torch.cat([torch.zeros(B, Sp, dtype=torch.bool), torch.tensor([1] + [0] * (stack.chunk - 1)).bool().expand(B, -1)], 1)
    pos = torch.cumsum(pad, 1) - 1
    att4d = prepare_attention_masks_4d(make_att_2d_masks(pad, att))
    embeds = [prefix, suffix]
    with torch.no_grad():
        for L in range(start):
            embeds = stack.layer(L, embeds, att4d, pos, adarms)
    return pv.StepCache(start, embeds, att4d, pos, adarms, {"vlm": prefix_pad, "ae": suffix_pad})


SPEC = {"vlm": [1, 2], "ae": [1, 3]}


def setup(dtype=torch.float32, c_scale=1.0, seed=0):
    torch.manual_seed(seed)
    tj = TinyJoint(dtype=dtype)
    stack = tj.stack()
    specs = pv.module_specs(SPEC)
    wrappers = pv.install(tj, specs, lambda sp, di, do: pv.default_c(sp.kind, di, do, c_scale))
    return tj, stack, wrappers


# ---------------------------------------------------------------------------- component linear vs reference
def test_component_linear_matches_reference():
    torch.manual_seed(0)
    lin = nn.Linear(24, 16, bias=False)
    mine = pv.PiComponentLinear(lin, 20)
    theirs = ref.ComponentLinear(lin, 20)
    with torch.no_grad():
        theirs.V.copy_(mine.V)
        theirs.U.copy_(mine.U)
    x = torch.randn(3, 7, 24)
    m = torch.rand(3, 7, 20)
    d = torch.rand(3, 7)
    r = torch.rand(3, 7) > 0.5
    for routing in (None, r):
        for w in (mine, theirs):
            w.mode, w.mask, w.delta_mask, w.routing_mask = "component", m, d, routing
        torch.testing.assert_close(mine(x), theirs(x), rtol=1e-5, atol=1e-5)
    # gradients wrt V, U and the mask agree too
    m1 = m.clone().requires_grad_(True)
    m2 = m.clone().requires_grad_(True)
    mine.mask, theirs.mask, mine.routing_mask, theirs.routing_mask = m1, m2, None, None
    (mine(x) ** 2).sum().backward()
    (theirs(x) ** 2).sum().backward()
    torch.testing.assert_close(mine.V.grad, theirs.V.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(mine.U.grad, theirs.U.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(m1.grad, m2.grad, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_component_linear_ones_is_bit_exact(dtype):
    torch.manual_seed(1)
    lin = nn.Linear(24, 16, bias=True).to(dtype)
    w = pv.PiComponentLinear(lin, 20)
    x = torch.randn(3, 7, 24).to(dtype)
    w.mode, w.mask, w.delta_mask = "component", torch.ones(3, 7, 20), torch.ones(3, 7)
    assert w(x).dtype == dtype
    assert torch.equal(w(x), lin(x))
    w.mode = "target"
    assert torch.equal(w(x), lin(x))
    assert w.weight.dtype == dtype


def test_faithfulness_and_minimality_match_reference():
    torch.manual_seed(2)
    lins = {"a": nn.Linear(12, 8, bias=False), "b": nn.Linear(8, 12, bias=False)}
    mine = {n: pv.PiComponentLinear(l, 10) for n, l in lins.items()}
    assert ref.faithfulness_loss(mine).item() > 0  # the reference loss runs on the port's wrappers
    expect = sum((w.W_target - (w.V @ w.U).T).pow(2).sum() for w in mine.values()) / sum(w.W_target.numel() for w in mine.values())
    torch.testing.assert_close(ref.faithfulness_loss(mine), expect)
    ci = {"a": torch.rand(2, 5, 10), "b": torch.rand(2, 5, 10)}
    want = ref.importance_minimality_loss(ci, 1.3, 1e-12, 0.5, 1)
    got = pv.importance_minimality_loss(ci, None, 1.3, 1e-12, 0.5)
    torch.testing.assert_close(got, want)
    allvalid = {n: torch.ones(2, 5, dtype=torch.bool) for n in ci}
    torch.testing.assert_close(pv.importance_minimality_loss(ci, allvalid, 1.3, 1e-12, 0.5), want)
    # invalid positions contribute nothing: equal to dropping them
    valid = {n: torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]).bool() for n in ci}
    kept = {n: c.reshape(-1, 10)[valid[n].reshape(-1)][None] for n, c in ci.items()}
    torch.testing.assert_close(
        pv.importance_minimality_loss(ci, valid, 1.3, 1e-12, 0.5), ref.importance_minimality_loss(kept, 1.3, 1e-12, 0.5, 1)
    )


# ---------------------------------------------------------------------------- joint stack
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_install_keeps_target_and_ones_is_bit_exact(dtype):
    torch.manual_seed(3)
    tj = TinyJoint(dtype=dtype)
    stack = tj.stack()
    cache0 = tiny_cache(stack, dtype=dtype)
    with torch.no_grad():
        v_orig = pv.run_layers(stack, cache0, {}, use_checkpoint=False)
    wrappers = pv.install(tj, pv.module_specs(SPEC), lambda sp, di, do: pv.default_c(sp.kind, di, do))
    assert all(type(getattr(tj.paligemma_with_expert.gemma_expert.model.layers[1].self_attn, f"{k}_proj")) is pv.PiComponentLinear for k in "qkvo")
    v_tgt, acts = pv.target_pass(stack, cache0, wrappers)
    assert torch.equal(v_tgt, v_orig)
    assert acts["vlm.01.q"].data_ptr() == acts["vlm.01.k"].data_ptr()  # q/k/v read the same normed hidden state
    assert acts["vlm.01.q"].shape == (2, 10, 64) and acts["ae.03.o"].shape == (2, 6, 128)
    # restart at the first decomposed layer (cached layers before it)
    cache1 = tiny_cache(stack, dtype=dtype, start=1)
    ci = {n: torch.rand(*acts[n].shape[:-1], w.C) for n, w in wrappers.items()}
    ones_m, ones_d = pv.ones_masks(ci)
    with torch.no_grad():
        assert torch.equal(pv.run_layers(stack, cache1, wrappers, use_checkpoint=False), v_orig)
        assert torch.equal(pv.run_layers(stack, cache1, wrappers, ones_m, ones_d, use_checkpoint=False), v_orig)
    # with grad + checkpoint, still bit-exact
    ones_req = {n: m.clone().requires_grad_(True) for n, m in ones_m.items()}
    v = pv.run_layers(stack, cache1, wrappers, ones_req, ones_d, use_checkpoint=True)
    assert torch.equal(v.detach(), v_orig)
    # uninstall restores plain Linear
    pv.uninstall(tj, wrappers)
    with torch.no_grad():
        assert torch.equal(pv.run_layers(stack, cache0, {}, use_checkpoint=False), v_orig)


def _direct_forward(tj, stack, cache, wrappers, masks, deltas):
    """Masked forward through the reference ComponentLinear (direct Σ m U Vᵀ + m_Δ Δ form), no checkpoint."""
    swapped = {}
    for n, w in wrappers.items():
        parent_path, _, attr = w.spec.path.rpartition(".")
        r = ref.ComponentLinear(nn.Linear(w.in_features, w.out_features, bias=False), w.C)
        with torch.no_grad():
            r.W_target.copy_(w.W_target)
            r.V.copy_(w.V)
            r.U.copy_(w.U)
        r.mode, r.mask, r.delta_mask = "component", masks[n], deltas[n]
        r.weight = r.W_target  # compute_layer_complete reads o_proj.weight.dtype
        setattr(tj.get_submodule(parent_path), attr, r)
        swapped[n] = r
    try:
        return pv.run_layers(stack, cache, {}, use_checkpoint=False)
    finally:
        for n, w in wrappers.items():
            parent_path, _, attr = w.spec.path.rpartition(".")
            setattr(tj.get_submodule(parent_path), attr, w)


def test_masked_forward_matches_reference_component_linear():
    tj, stack, wrappers = setup()
    cache = tiny_cache(stack, start=1)
    torch.manual_seed(4)
    masks = {n: torch.rand(*cache.valid[w.spec.stream].shape, w.C) for n, w in wrappers.items()}
    deltas = {n: torch.rand(*cache.valid[w.spec.stream].shape) for n, w in wrappers.items()}
    with torch.no_grad():
        mine = pv.run_layers(stack, cache, wrappers, masks, deltas, use_checkpoint=False)
        theirs = _direct_forward(tj, stack, cache, wrappers, masks, deltas)
    torch.testing.assert_close(mine, theirs, rtol=1e-4, atol=1e-5)
    assert (mine - pv.run_layers(stack, cache, wrappers, use_checkpoint=False)).abs().max() > 1e-4  # masks matter


def test_checkpoint_gradients_match_plain():
    tj, stack, wrappers = setup()
    cache = tiny_cache(stack, start=1)
    v_t, _ = pv.target_pass(stack, cache, wrappers)
    cache.v_target = v_t
    inv_var = torch.ones(3)
    torch.manual_seed(5)
    masks = {n: torch.rand(*cache.valid[w.spec.stream].shape, w.C) for n, w in wrappers.items()}
    deltas = {n: torch.rand(*cache.valid[w.spec.stream].shape) for n, w in wrappers.items()}
    routing = pv.sample_routing(wrappers, cache)
    grads = []
    for ck in (False, True):
        ms = {n: m.clone().requires_grad_(True) for n, m in masks.items()}
        for w in wrappers.values():
            w.V.grad = w.U.grad = None
        loss = pv.velocity_divergence(pv.run_layers(stack, cache, wrappers, ms, deltas, routing, use_checkpoint=ck), v_t, inv_var)
        loss.backward()
        grads.append(([ms[n].grad for n in ms], [w.V.grad.clone() for w in wrappers.values()]))
    for a, b in zip(grads[0][0] + grads[0][1], grads[1][0] + grads[1][1], strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)


def test_routing_per_stream():
    tj, stack, wrappers = setup()
    cache = tiny_cache(stack, start=1)
    torch.manual_seed(6)
    r = pv.sample_routing(wrappers, cache)
    assert r["vlm.01.q"].shape == (2, 10) and r["ae.03.o"].shape == (2, 6)
    vlm = torch.stack([r[n] for n in r if n.startswith("vlm")]).sum(0)
    ae = torch.stack([r[n] for n in r if n.startswith("ae")]).sum(0)
    assert vlm.min() >= 1 and vlm.max() <= 8 and ae.min() >= 1 and ae.max() <= 8  # k ~ U{1..M_stream}


# ---------------------------------------------------------------------------- CI transformer
def test_ci_transformer_dedupe_equals_reference_on_one_stream():
    """With one stream, no padding and proj_in columns of q/k/v summed, the port equals ref.CITransformer."""
    torch.manual_seed(7)
    lins = {f"ae.00.{k}": nn.Linear(32 if k != "o" else 128, 16) for k in "qkvo"}
    specs = {n: pv.ModuleSpec(n, "ae", 0, n[-1], "") for n in lins}
    wr = {n: pv.PiComponentLinear(lins[n], 6 + i, specs[n]) for i, n in enumerate(lins)}
    rcfg = ref.Config(C_per_module={n: w.C for n, w in wr.items()}, ci_d_model=32, ci_n_blocks=2, ci_n_heads=4, ci_mlp_hidden=64, seq_len=16)
    theirs = ref.CITransformer({n: w.in_features for n, w in wr.items()}, rcfg.C_per_module, rcfg)
    gd, mg = pv.ci_groups(wr)
    mine = pv.PiCITransformer(gd, mg, rcfg.C_per_module, pv.CIConfig(d_model=32, n_blocks=2, n_heads=4, mlp_hidden=64, max_len=16))
    # copy weights; proj_in: reference column blocks in alphabetical module order (k, o, q, v)
    sd = {k: v for k, v in theirs.state_dict().items() if not k.startswith("proj_")}
    mine.load_state_dict({**mine.state_dict(), **sd})
    W = theirs.proj_in.weight.detach()
    blocks = dict(zip(theirs.module_order, W.split([wr[n].in_features for n in theirs.module_order], dim=1), strict=True))
    with torch.no_grad():
        assert mine.groups["ae"] == ["ae.00.o", "ae.00.qkv"]
        mine.proj_in["ae"].weight.copy_(torch.cat([blocks["ae.00.o"], blocks["ae.00.k"] + blocks["ae.00.q"] + blocks["ae.00.v"]], 1))
        mine.proj_in["ae"].bias.copy_(theirs.proj_in.bias)
        mine.proj_out["ae"].weight.copy_(theirs.proj_out.weight)
        mine.proj_out["ae"].bias.copy_(theirs.proj_out.bias)
    x = torch.randn(2, 9, 32)
    acts = {"ae.00.q": x, "ae.00.k": x, "ae.00.v": x, "ae.00.o": torch.randn(2, 9, 128)}
    lo_t, up_t, pre_t = theirs(acts)
    lo_m, up_m, pre_m = mine(acts)
    for n in acts:
        torch.testing.assert_close(pre_m[n], pre_t[n], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(lo_m[n], lo_t[n])


def test_ci_transformer_two_streams_and_padding():
    tj, stack, wrappers = setup()
    cache = tiny_cache(stack, start=1)
    _, acts = pv.target_pass(stack, cache, wrappers)
    gd, mg = pv.ci_groups(wrappers)
    assert set(gd) == {"vlm.01.qkv", "vlm.01.o", "vlm.02.qkv", "vlm.02.o", "ae.01.qkv", "ae.01.o", "ae.03.qkv", "ae.03.o"}
    ci = pv.PiCITransformer(gd, mg, {n: w.C for n, w in wrappers.items()}, pv.CIConfig(d_model=32, n_blocks=2, n_heads=4, mlp_hidden=64, max_len=32))
    assert ci.proj_in["vlm"].in_features == 2 * (64 + 128) and ci.proj_in["ae"].in_features == 2 * (32 + 128)
    lo, up, pre = ci(acts, cache.valid)
    assert lo["vlm.02.o"].shape == (2, 10, wrappers["vlm.02.o"].C) and lo["ae.01.q"].shape == (2, 6, wrappers["ae.01.q"].C)
    assert all(((v >= 0) & (v <= 1)).all() for v in lo.values())
    # padded keys do not influence valid positions
    acts2 = {n: a.clone() for n, a in acts.items()}
    for n in acts2:
        if n.startswith("vlm"):
            acts2[n][0, -3:] += 5.0
    lo2, _, _ = ci(acts2, cache.valid)
    torch.testing.assert_close(lo2["ae.03.q"], lo["ae.03.q"])
    torch.testing.assert_close(lo2["vlm.01.q"][0, :-3], lo["vlm.01.q"][0, :-3])


# ---------------------------------------------------------------------------- PPGD + a training step
def test_ppgd_grads_via_total_backward_equal_autograd_grad():
    tj, stack, wrappers = setup()
    cache = tiny_cache(stack, start=1)
    cache.v_target, acts = pv.target_pass(stack, cache, wrappers)
    gd, mg = pv.ci_groups(wrappers)
    ci_fn = pv.PiCITransformer(gd, mg, {n: w.C for n, w in wrappers.items()}, pv.CIConfig(d_model=32, n_blocks=1, n_heads=4, mlp_hidden=64, max_len=32))
    cfg = ref.Config(C_per_module={})
    ppgd = pv.PiPersistentPGD(wrappers, {"vlm": 10, "ae": 6}, 2, torch.device("cpu"), cfg)
    inv_var = torch.ones(3)
    lo, _, _ = ci_fn(acts, cache.valid)
    loss = ppgd.pi_recon_loss(stack, wrappers, cache, lo, inv_var)
    want = torch.autograd.grad(loss, list(ppgd.sources.values()), retain_graph=True)
    (0.5 * loss).backward()
    for g, s in zip(want, ppgd.sources.values(), strict=True):
        torch.testing.assert_close(s.grad / 0.5, g)


def test_training_step_runs_and_moves_ppgd():
    import train  # noqa: PLC0415

    tj, stack, wrappers = setup()
    cache = tiny_cache(stack, start=1)
    gd, mg = pv.ci_groups(wrappers)
    ci_fn = pv.PiCITransformer(gd, mg, {n: w.C for n, w in wrappers.items()}, pv.CIConfig(d_model=32, n_blocks=1, n_heads=4, mlp_hidden=64, max_len=32))
    cfg = ref.Config(C_per_module={n: w.C for n, w in wrappers.items()}, n_steps=4)
    ppgd = pv.PiPersistentPGD(wrappers, {"vlm": 10, "ae": 6}, 2, torch.device("cpu"), cfg)
    comp = [p for w in wrappers.values() for p in (w.V, w.U)]
    opt = torch.optim.AdamW(comp + list(ci_fn.parameters()), lr=1e-3, weight_decay=0.0)
    src0 = {n: s.detach().clone() for n, s in ppgd.sources.items()}
    V0 = wrappers["ae.03.q"].V.detach().clone()
    inv_var = torch.ones(3)
    out = train.train_step(0, cfg, stack, wrappers, ci_fn, ppgd, opt, comp, cache, inv_var, use_checkpoint=True)
    assert set(out) >= {"loss/faith", "loss/imp", "loss/stoch", "loss/ppgd", "loss/total"}
    assert all(torch.isfinite(torch.tensor(v)) for v in out.values())
    assert not torch.equal(V0, wrappers["ae.03.q"].V)
    assert any(not torch.equal(src0[n], s) for n, s in ppgd.sources.items())
    assert ppgd.t == cfg.ppgd_inner_steps + 1
    ev = pv.eval_mask_strategies(stack, wrappers, cache, ci_fn(train.ci_inputs(stack, cache, wrappers)[1], cache.valid)[0], inv_var)
    assert ev["D_ones_with_delta"] == 0.0 and ev["maxabs_ones_with_delta"] == 0.0
    pg = pv.eval_pgd_recon(stack, wrappers, cache, ci_fn(train.ci_inputs(stack, cache, wrappers)[1], cache.valid)[0], inv_var, n_steps=3, read_out=[0])
    assert pg["PGDRecon_3step"] >= 0.0 and "PGDRecon_0step" in pg


def test_faithfulness_warmup_reduces_delta():
    import train  # noqa: PLC0415

    tj, stack, wrappers = setup()
    before = ref.faithfulness_loss(wrappers).item()
    hist = train.faithfulness_warmup(wrappers, steps=200, lr=1e-2)
    after = ref.faithfulness_loss(wrappers).item()
    assert after < 1e-3 * before, (before, after, hist[-3:])


def test_parse_and_c_rule():
    assert pv.parse_layers(pv.CONFIGS["B"]) == {"vlm": [3, 4, 8], "ae": [12, 13, 14, 16]}
    assert pv.parse_layers(pv.CONFIGS["A"]) == {"vlm": [], "ae": [16]}
    # PREREG C table
    assert pv.default_c("q", 2048, 2048) == 2048 and pv.default_c("o", 2048, 2048) == 4096
    assert pv.default_c("k", 2048, 256) == 256 and pv.default_c("v", 2048, 256) == 512
    assert pv.default_c("q", 1024, 2048) == 1024 and pv.default_c("o", 2048, 1024) == 2048
    specs = pv.module_specs(pv.parse_layers(pv.CONFIGS["B"]))
    assert len(specs) == 28 and specs[0].path.endswith("language_model.layers.3.self_attn.q_proj")
    assert sum(pv.is_eval_episode(e) for e in range(1693)) in range(140, 200)


# ---------------------------------------------------------------------------- expert-only fast path (config A)
def test_expert_cache_matches_joint_path():
    """Only expert matrices decomposed → the expert-only path with cached VLM K/V (padding compacted away)
    gives the joint path's velocity, in target mode, in masked mode and in gradients."""
    torch.manual_seed(8)
    tj = TinyJoint()
    stack = tj.stack()
    wrappers = pv.install(tj, pv.module_specs({"vlm": [], "ae": [2, 3]}), lambda sp, di, do: pv.default_c(sp.kind, di, do))
    cache = tiny_cache(stack, start=2)
    ec, idx, nv = pv.expert_cache_from(stack, cache)
    assert ec.kv[2][0].shape == (2, 1, 10, 16) and nv.tolist() == [7, 10] and (idx[0, 7:] == -1).all()
    v_joint, acts_j = pv.target_pass(stack, cache, wrappers)
    v_exp, acts_e = pv.target_pass(stack, ec, wrappers)
    torch.testing.assert_close(v_exp, v_joint, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(acts_e["ae.03.o"], acts_j["ae.03.o"], rtol=1e-5, atol=1e-6)
    masks = {n: torch.rand(2, 6, w.C) for n, w in wrappers.items()}
    deltas = {n: torch.rand(2, 6) for n in wrappers}
    grads = []
    for c in (cache, ec):
        ms = {n: m.clone().requires_grad_(True) for n, m in masks.items()}
        v = pv.run_layers(stack, c, wrappers, ms, deltas, None, use_checkpoint=True)
        (v**2).sum().backward()
        grads.append((v.detach(), [ms[n].grad for n in ms]))
    torch.testing.assert_close(grads[0][0], grads[1][0], rtol=1e-5, atol=1e-6)
    for a, b in zip(grads[0][1], grads[1][1], strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)
    # attention capture: rows sum to 1, padded keys get 0
    att: dict = {}
    with torch.no_grad():
        pv.run_layers(stack, ec, wrappers, attn=att)
    assert set(att) == {2, 3} and att[2].shape == (2, 8, 6, 10 + 6)
    torch.testing.assert_close(att[2].sum(-1), torch.ones(2, 8, 6))
    assert att[2][0, :, :, 7:10].abs().max() == 0
