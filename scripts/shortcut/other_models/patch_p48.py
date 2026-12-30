"""T110 (phase48): closed-loop patching for GR00T N1.7 and MolmoAct2 under the T105 paper protocol.

loaders.py uses this module when the SC_PATCH spec has "p48": true (patch_lib.py keeps serving the T096 / T097 specs).
Each model's own generation path runs unchanged for instruction A; only the context its action generator reads at the
patched denoising steps is replaced (GR00T: the DiT's vl tokens, via a wrapper around the DiT forward; MolmoAct2: the
action expert's per-layer K/V, via a wrapper around forward_with_context). With nothing patched the output is the
model's own, bit for bit (PROTOCOL §6).

The action generator of both models reads its context without positions on the context side, so a patched context is
a token set: the base run's tokens outside the patched regions plus, for every patch, the region's tokens from its
source run (lengths may differ). Tokens are kept in the base run's order (a source region is placed where the base's
region was), so a self-patch is the unpatched context bit for bit.

Runs (all on the same observation, at each policy call that starts a chunk):
  A  the policy's own prompt (instruction A)
  B  the source prompt (instruction B = spec["source_map"][A])
  C  a resample prompt: C = spec["alt_map"][A][random.Random(f"{alt_seed}:{init}").randrange(n)], init = run_eval's
     CALL_STATE["init"] (T105's rule; loaders.py preprocesses it)
  E  an edited run: spec["edges"] (the B prompt with frozen attention edges) or spec["resid"] (the A prompt with B's
     residual stream at the instruction words over a layer range; equal token counts only)

Spec (JSON):
  p48: true;  source_map {A: B};  alt_map {A: [C, ...]}, alt_seed (default 105)
  base: "A" | "B" | "E"                       run whose tokens fill everything outside the patched regions (default A)
  patch: [{"region": r, "src": "A"|"B"|"C"|"E"|"rot"}]   rot: A + (B − A) Q in region r (aligned positions only)
  rot_seed (default 1): T105's fixed rotations (patch_hooks._rotation). MolmoAct2: keys seed + 10**6, values seed, per
         LLM layer, over the token's whole K / V vector (all KV heads: the expert's context projection reads the whole
         vector). GR00T: one rotation (seed, layer 0) of the vl token (the DiT derives K and V from it).
  layers (MolmoAct2): LLM layers whose expert context is patched (others: the base run's); default all
  part (MolmoAct2): kv | k | v   (k / v: aligned positions; the other part stays the base run's)
  stage (GR00T): vl (default) | feat — feat: the token set is formed from the layer-16 features, the vl
         self-attention runs on it, and its output is the context
  steps: denoising steps that read the patched context (others read A's own); when: all | pre | post (CALL_STATE
         "grasped", as T105's E4)
  edges: {"layers": [...]} (the E run) — GR00T: vl self-attention layers where the query group q (default "img")
         reads A's keys / values of the key group k (a region or a list of regions, default "text" = every non-image
         token) and its own run's keys elsewhere (frz_WA: q img_wrist, k img_front; frz_WT: img_wrist ← text; frz_AT:
         img_front ← text); MolmoAct2: LLM layers where post queries read A's keys / values of the instruction side (the user-turn
         tokens before the post region; everything earlier is the same in A and B)
  resid: {"s": s, "e": e} (the E run) — A's prompt; B's residual at the instruction words entering layer s, A's again
         entering layer e + 1 (GR00T: backbone layers 0–15, s = 16 means the layer-16 features; MolmoAct2: LLM 0–35)
  check: true — compute the PROTOCOL §6 checks at the first check_calls calls (default 2; written to the patch log);
         the policy then acts as base A

Regions
  MolmoAct2: all, img, text (user turn), pre (user turn before the instruction words), instr, post (everything after
             the instruction words: "." · setup · state · control mode · question · assistant header), setup (post
             minus state and tail), state, tail (" Given" to the end)
  GR00T:     all, img, img_front (agentview, first image), img_wrist (second image), text (non-image), instr, tail
             (<|im_end|> to the end), wrap (non-image tokens up to the last image)
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
ALT_SEEN: dict[str, int] = {}  # resample instructions used (loaders.py counts them)


def _ph() -> Any:
    sys.path.insert(0, str(HERE.parent / "circuit"))
    import patch_hooks

    return patch_hooks


def _when_ok(spec: dict) -> bool:
    when = spec.get("when", "all")
    if when == "all":
        return True
    held = bool(_ph().CALL_STATE.get("grasped"))
    return held if when == "post" else not held


def alt_instruction(spec: dict, instr_a: str) -> str:
    """T105's resample rule (patch_hooks.alt_prompt)."""
    pool = spec["alt_map"][instr_a]
    init = int(_ph().CALL_STATE.get("init", 0))
    c = pool[random.Random(f"{int(spec.get('alt_seed', 105))}:{init}").randrange(len(pool))]
    assert c != instr_a, "alt instruction equals the given one"
    return c


def _rotation(seed: int, L: int, d: int) -> Any:
    return _ph()._rotation(seed, L, d)


def needed_runs(spec: dict) -> set[str]:
    runs = {"A", spec.get("base", "A")}
    for p in spec.get("patch", []):
        runs |= {"A", "B"} if p["src"] == "rot" else {p["src"]}
    if spec.get("edges") is not None or spec.get("resid") is not None:
        runs |= {"A", "B", "E"}
    return runs


class Log:
    def __init__(self, path: str | None) -> None:
        self.path, self.n, self.patched, self.extra = path, 0, 0, {}

    def tick(self, patched: bool, **kw: Any) -> None:
        self.n += 1
        self.patched += int(patched)
        for k, v in kw.items():
            self.extra.setdefault(k, []).append(v)
        if self.path:
            with open(self.path, "w") as f:
                json.dump({"calls": self.n, "patched": self.patched, "alt_seen": ALT_SEEN,
                           **{k: v[-400:] for k, v in self.extra.items()}}, f)


def attach(policy: Any, kind: str, spec: dict, log_path: str | None = None) -> None:
    (_attach_molmoact2 if kind == "molmoact2" else _attach_groot)(policy, spec, Log(log_path))


# ------------------------------------------------------------------------------------------ token-set plan


def _pieces(idx: Any) -> list[tuple[int, int]]:
    """Contiguous runs of a sorted position list as (start, end) inclusive."""
    out: list[tuple[int, int]] = []
    for i in idx.tolist():
        if out and i == out[-1][1] + 1:
            out[-1] = (out[-1][0], i)
        else:
            out.append((i, i))
    return out


def _place(idx_src: Any, idx_base: Any, T: int) -> Any:
    """Sort keys that put a source region's tokens where the base run's region was: aligned → the base positions;
    the same number of contiguous pieces → spread over each base piece; otherwise after everything."""
    dev = idx_src.device
    if len(idx_src) == len(idx_base):
        return idx_base.double()
    ps, pb = _pieces(idx_src), _pieces(idx_base)
    if len(ps) == len(pb) and len(ps) > 0:
        keys = []
        for (s0, s1), (b0, b1) in zip(ps, pb, strict=True):
            n = s1 - s0 + 1
            keys.append(torch.linspace(b0, b1, n, dtype=torch.float64, device=dev) if n > 1
                        else torch.tensor([float(b0)], dtype=torch.float64, device=dev))
        return torch.cat(keys)
    return T + torch.arange(len(idx_src), dtype=torch.float64, device=dev)


def make_plan(R: dict[str, dict], T: dict[str, int], spec: dict) -> dict:
    """Segments of the patched token set. R[X] = regions of run X, T[X] = its token count."""
    base = spec.get("base", "A")
    keep = torch.ones(T[base], dtype=torch.bool, device=R[base]["all"].device)
    for p in spec.get("patch", []):
        keep[R[base][p["region"]]] = False
    segs = [{"src": base, "idx": torch.nonzero(keep).flatten()}]
    keys = [segs[0]["idx"].double()]
    for p in spec.get("patch", []):
        r = p["region"]
        if p["src"] == "rot":
            ia, ib = R["A"][r], R["B"][r]
            assert len(ia) == len(ib), f"rot needs aligned positions ({r}: {len(ia)} vs {len(ib)})"
            segs.append({"src": "rot", "idx": ia, "idx_b": ib})
            keys.append(_place(ia, R[base][r], T[base]))
        else:
            idx = R[p["src"]][r]
            segs.append({"src": p["src"], "idx": idx})
            keys.append(_place(idx, R[base][r], T[base]))
    return {"segs": segs, "order": torch.argsort(torch.cat(keys), stable=True)}


def gather(plan: dict, get: Any, rot: Any = None) -> Any:
    """get(X, idx) → (1, n, D) tokens of run X; rot(xa, xb) → rotated tokens. Returns (1, N, D) in plan order."""
    parts = []
    for s in plan["segs"]:
        if s["src"] == "rot":
            parts.append(rot(get("A", s["idx"]), get("B", s["idx_b"])))
        else:
            parts.append(get(s["src"], s["idx"]))
    return torch.cat(parts, 1)[:, plan["order"]]


def gather_flags(plan: dict, flags: dict[str, Any]) -> Any:
    """Per-token flags (bool vectors of each run) in plan order (rot tokens: A's)."""
    parts = [flags["A" if s["src"] == "rot" else s["src"]][s["idx"]] for s in plan["segs"]]
    return torch.cat(parts)[plan["order"]]


def rot_mix(xa: Any, xb: Any, Q: Any) -> Any:
    """xa + (xb − xa) Q in fp32 (autocast off: a bf16 matmul would round the rotated difference)."""
    with torch.autocast(device_type=xa.device.type, enabled=False):
        return (xa.float() + (xb.float() - xa.float()) @ Q.to(xa.device).float()).to(xa.dtype)


def _rel(a: Any, b: Any, ref: Any = None) -> float:
    d = (a.float() - b.float()).norm().item()
    r = (ref if ref is not None else b).float().norm().item() or 1.0
    return d / r


def _maxabs(a: Any, b: Any) -> float:
    if a.shape != b.shape:
        return float("nan")
    return (a.float() - b.float()).abs().max().item()


def _rot_eye(act: Any, sp_rot: dict, sp_plain: dict) -> float:
    """rot with Q = I equals the plain region patch (patch_hooks._rotation answered with identities)."""
    ph = _ph()

    class Eye(dict):
        def __contains__(self, k: object) -> bool:
            return True

        def __getitem__(self, k: Any) -> Any:
            return torch.eye(k[2])

    saved = ph._ROT
    ph._ROT = Eye()
    try:
        a = act(sp_rot)
    finally:
        ph._ROT = saved
    return _maxabs(a, act(sp_plain))


def _alt_is_src(pol: Any, act: Any, sp: dict) -> Any:
    """Run sp with C := B (the resample prompt replaced by the source prompt)."""
    saved = getattr(pol, "_sc_alt", None)
    pol._sc_alt = pol._sc_src
    try:
        return act(sp)
    finally:
        pol._sc_alt = saved


# ------------------------------------------------------------------------------------------ GR00T N1.7


def groot_regions(ids: list, im: Any, tk: Any) -> dict:
    VE, IME = tk.convert_tokens_to_ids("<|vision_end|>"), tk.convert_tokens_to_ids("<|im_end|>")
    last_ve = max(i for i, x in enumerate(ids) if x == VE)
    ime = ids.index(IME, last_ve)
    T = len(ids)
    img = torch.nonzero(im).flatten()
    pcs = _pieces(img)
    assert len(pcs) == 2, f"expected two images, got {len(pcs)} image token runs"
    r = {"all": list(range(T)), "img": img.tolist(), "img_front": list(range(pcs[0][0], pcs[0][1] + 1)),
         "img_wrist": list(range(pcs[1][0], pcs[1][1] + 1)), "text": torch.nonzero(~im).flatten().tolist(),
         "instr": list(range(last_ve + 1, ime)), "tail": list(range(ime, T)),
         "wrap": [i for i in range(last_ve + 1) if not bool(im[i])]}
    return {k: torch.tensor(v, device=im.device, dtype=torch.long) for k, v in r.items()}


def _attach_groot(pol: Any, spec: dict, log: Log) -> None:
    import os

    import torch.nn.functional as F  # noqa: N812
    from transformers import AutoTokenizer
    from transformers.feature_extraction_utils import BatchFeature

    tk = AutoTokenizer.from_pretrained(os.environ["SC_GROOT_PROC"])
    gm = pol._groot_model
    ah = gm.action_head
    dit = ah.model
    vsa = ah.vl_self_attention
    lm_layers = gm.backbone.language_model.layers
    n_lm = len(lm_layers)
    img_tok = gm.backbone.model.config.image_token_id
    nst = ah.num_inference_timesteps
    orig = gm.get_action
    dit_fwd = dit.forward
    ST: dict[str, Any] = {"k": 0, "P": None}

    def dit_wrap(*a: Any, **kw: Any) -> Any:
        k = ST["k"]
        ST["k"] += 1
        P = ST["P"]
        if P is not None and k in P["steps"]:
            kw.update(encoder_hidden_states=P["enc"], image_mask=P["im"], backbone_attention_mask=P["va"])
        return dit_fwd(*a, **kw)

    dit.forward = dit_wrap

    def vl_forward(f: Any, record: list | None = None, frozen: dict | None = None) -> Any:
        """= ah.vl_self_attention(ah.vlln(f)). record: append each block's attention input (normed); frozen:
        {"layers", "xa": A's records, "q": query rows, "own": this run's key rows outside the key group, "fa": A's
        key-group rows} (ascending positions) — at those layers the query rows read [own keys; A's key-group keys]."""
        x = ah.vlln(f).contiguous()
        for li, blk in enumerate(vsa.transformer_blocks):
            hs = []
            if record is not None:
                hs.append(blk.attn1.register_forward_pre_hook(lambda m, a: record.append(a[0].detach())))
            if frozen is not None and li in frozen["layers"]:
                def post(mod: Any, args: Any, out: Any, li: int = li) -> Any:
                    xb, xa = args[0], frozen["xa"][li]
                    qr, own, fa = frozen["q"], frozen["own"], frozen["fa"]
                    H = mod.heads
                    q = mod.to_q(xb[:, qr])
                    kk = torch.cat([mod.to_k(xb[:, own]), mod.to_k(xa[:, fa])], 1)
                    vv = torch.cat([mod.to_v(xb[:, own]), mod.to_v(xa[:, fa])], 1)
                    d = q.shape[-1] // H

                    def sp(t: Any) -> Any:
                        return t.view(1, -1, H, d).transpose(1, 2)

                    o = F.scaled_dot_product_attention(sp(q), sp(kk), sp(vv), dropout_p=0.0, is_causal=False)
                    o = mod.to_out[1](mod.to_out[0](o.transpose(1, 2).reshape(1, -1, H * d).to(q.dtype)))
                    out = out.clone()
                    out[:, qr] = o.to(out.dtype)
                    return out
                hs.append(blk.attn1.register_forward_hook(post))
            try:
                x = blk(x)
            finally:
                for h in hs:
                    h.remove()
        return x

    def backbone(bin_: Any, rec_idx: Any = None, inject: dict | None = None) -> tuple:
        """gm.backbone(bin_) → (features, image mask, attention mask, records). rec_idx: record every layer's input
        (and the layer-16 features) at those positions; inject: {"idx", "s", "e", "A", "B": records} — B's residual
        entering layer s, A's entering e + 1."""
        rec: dict = {}
        hooks = []
        if rec_idx is not None:
            for L, layer in enumerate(lm_layers):
                def hk(mod: Any, args: Any, kwargs: Any, L: int = L) -> None:
                    rec[L] = (args[0] if args else kwargs["hidden_states"])[:, rec_idx].detach().clone()
                hooks.append(layer.register_forward_pre_hook(hk, with_kwargs=True))
        if inject is not None and inject["s"] < n_lm:
            def mk(L: int, src: str) -> Any:
                def hk(mod: Any, args: Any, kwargs: Any) -> Any:
                    h = (args[0] if args else kwargs["hidden_states"]).clone()
                    h[:, inject["idx"]] = inject[src][L].to(h.dtype)
                    if args:
                        return (h, *args[1:]), kwargs
                    return args, {**kwargs, "hidden_states": h}
                return hk
            hooks.append(lm_layers[inject["s"]].register_forward_pre_hook(mk(inject["s"], "B"), with_kwargs=True))
            if inject["e"] + 1 < n_lm:
                hooks.append(lm_layers[inject["e"] + 1].register_forward_pre_hook(mk(inject["e"] + 1, "A"),
                                                                                    with_kwargs=True))
        try:
            out = gm.backbone(bin_)
        finally:
            for h in hooks:
                h.remove()
        f = out.backbone_features
        if rec_idx is not None:
            rec["feat"] = f[:, rec_idx].detach().clone()
        if inject is not None and inject["s"] >= n_lm:  # s = 16: the layer-16 features only
            f = f.clone()
            f[:, inject["idx"]] = inject["B"]["feat"].to(f.dtype)
        return f, out.image_mask[0], out.backbone_attention_mask[0], rec

    def runs_for(binA: Any, sp: dict) -> dict:
        need = needed_runs(sp)
        bins = {"A": binA}
        if "B" in need:
            bins["B"], _ = gm.prepare_input(pol._filter_groot_inputs(pol._sc_src, include_action=False))
        if "C" in need:
            bins["C"], _ = gm.prepare_input(pol._filter_groot_inputs(pol._sc_alt, include_action=False))
        resid = sp.get("resid")
        idx_ab = None
        if resid is not None:
            ia = groot_regions(binA["input_ids"][0].tolist(), binA["input_ids"][0] == img_tok, tk)["instr"]
            ib = groot_regions(bins["B"]["input_ids"][0].tolist(), bins["B"]["input_ids"][0] == img_tok, tk)["instr"]
            assert len(ia) == len(ib) and binA["input_ids"].shape == bins["B"]["input_ids"].shape, \
                "resid needs equal token counts"
            idx_ab = {"A": ia, "B": ib}
        runs: dict[str, dict] = {}
        recs: dict = {}
        for X, b in bins.items():
            f, im, va, recs[X] = backbone(b, rec_idx=None if idx_ab is None else idx_ab.get(X))
            assert bool(va.all()), "GR00T padding in the prompt"
            runs[X] = {"f": f, "im": im, "va": va, "R": groot_regions(b["input_ids"][0].tolist(), im, tk)}
        recA: list = []
        for X in runs:
            runs[X]["v"] = vl_forward(runs[X]["f"], record=recA if X == "A" else None)
        if "E" in need:
            if sp.get("edges") is not None:
                ed = sp["edges"]
                kg = ed.get("k", "text")
                kg = [kg] if isinstance(kg, str) else list(kg)
                RA_, RB_ = runs["A"]["R"], runs["B"]["R"]

                def grp(R: dict) -> Any:
                    return torch.unique(torch.cat([R[k] for k in kg]))  # sorted

                kb = grp(RB_)
                own = RB_["all"][~torch.isin(RB_["all"], kb)]
                vE = vl_forward(runs["B"]["f"], frozen={"layers": set(ed["layers"]), "xa": recA,
                                                         "q": RB_[ed.get("q", "img")], "own": own, "fa": grp(RA_)})
                runs["E"] = {**runs["B"], "v": vE}
            else:
                fE, imE, vaE, _ = backbone(binA, inject={"idx": idx_ab["A"], "s": int(resid["s"]),
                                                         "e": int(resid["e"]), "A": recs["A"], "B": recs["B"]})
                runs["E"] = {"f": fE, "v": vl_forward(fE), "im": imE, "va": vaE, "R": runs["A"]["R"]}
        return runs

    def P_of(runs: dict, sp: dict) -> dict:
        plan = make_plan({X: r["R"] for X, r in runs.items()}, {X: r["f"].shape[1] for X, r in runs.items()}, sp)
        key = "f" if sp.get("stage") == "feat" else "v"
        rot = any(p["src"] == "rot" for p in sp.get("patch", []))
        Q = _rotation(int(sp.get("rot_seed", 1)), 0, runs["A"][key].shape[-1]) if rot else None
        x = gather(plan, lambda X, i: runs[X][key][:, i], rot=lambda a, b: rot_mix(a, b, Q))
        im = gather_flags(plan, {X: r["im"] for X, r in runs.items()})
        if key == "f":
            x = vl_forward(x)
        steps = set(sp["steps"]) if sp.get("steps") is not None else set(range(nst))
        return {"enc": x, "im": im[None], "va": torch.ones_like(im)[None], "steps": steps}

    def run_with(runA: dict, ain: Any, P: dict | None, noise: Any) -> Any:
        """The model's own action head on A's backbone output; P replaces the DiT context at P["steps"]."""
        boA = BatchFeature(data={"backbone_features": runA["f"], "backbone_attention_mask": runA["va"][None],
                                 "image_mask": runA["im"][None]})
        ST["k"], ST["P"] = 0, P
        try:
            out = ah.get_action(boA, ain, None, noise=noise)
        finally:
            ST["P"] = None
        assert ST["k"] == nst, f"DiT called {ST['k']} times, expected {nst}"
        return out

    def checks(inputs: dict, binA: Any, ain: Any) -> dict:
        from lerobot.policies.common.flow_matching import sample_noise

        noise = sample_noise((1, ah.config.action_horizon, ah.action_dim), binA["input_ids"].device,
                             dtype=torch.float32)
        res: dict = {}
        a0 = orig(inputs, None, noise=noise)["action_pred"]
        giB = pol._filter_groot_inputs(pol._sc_src, include_action=False)
        b0 = orig(giB, None, noise=noise)["action_pred"]
        res["dA_B"] = _rel(b0, a0)

        def act(sp: dict) -> Any:
            runs = runs_for(binA, sp)
            return run_with(runs["A"], ain, P_of(runs, sp), noise)["action_pred"]

        runs = runs_for(binA, {"patch": [{"region": "img", "src": "B"}]})
        RA, RB = runs["A"]["R"], runs["B"]["R"]
        res["nopatch_vs_orig"] = _maxabs(run_with(runs["A"], ain, None, noise)["action_pred"], a0)
        res["vl_forward_vs_module"] = _maxabs(vl_forward(runs["A"]["f"]), vsa(ah.vlln(runs["A"]["f"])))
        res["selfpatch_regions"] = _maxabs(act({"patch": [{"region": r, "src": "A"} for r in
                                                          ("img_front", "img_wrist", "instr")]}), a0)
        res["all_from_B_vs_baseB"] = _maxabs(act({"patch": [{"region": "all", "src": "B"}]}), b0)
        res["baseB_nopatch_vs_baseB"] = _maxabs(act({"base": "B", "patch": []}), b0)
        res["union_img_text_vs_baseB"] = _maxabs(act({"patch": [{"region": "img", "src": "B"},
                                                                {"region": "text", "src": "B"}]}), b0)
        res["union_front_wrist_vs_kv_img"] = _maxabs(
            act({"patch": [{"region": "img_front", "src": "B"}, {"region": "img_wrist", "src": "B"}]}),
            act({"patch": [{"region": "img", "src": "B"}]}))
        res["feat_all_from_B_vs_baseB"] = _maxabs(act({"stage": "feat", "patch": [{"region": "all", "src": "B"}]}),
                                                  b0)
        res["steps_none_vs_A"] = _maxabs(act({"patch": [{"region": "all", "src": "B"}], "steps": []}), a0)
        res["edges_none_E_img_vs_kv_img"] = _maxabs(act({"edges": {"layers": []},
                                                         "patch": [{"region": "img", "src": "E"}]}),
                                                    act({"patch": [{"region": "img", "src": "B"}]}))
        res["rs_CeqB_vs_baseB"] = _maxabs(_alt_is_src(pol, act, {"base": "B",
                                                                 "patch": [{"region": "text", "src": "C"}]}), b0)
        rE = runs_for(binA, {"edges": {"layers": list(range(len(vsa.transformer_blocks)))},
                             "patch": [{"region": "img", "src": "E"}]})
        res["edges_all_img_vs_A_rel"] = _rel(rE["E"]["v"][:, rE["E"]["R"]["img"]], rE["A"]["v"][:, rE["A"]["R"]["img"]])
        # explicit q / k = the default edges (frzT_img), and the wrist-route edges (frz_WA / frz_WT / frz_AT)
        res["edges_explicit_q_img_k_text_vs_default"] = _maxabs(
            act({"edges": {"layers": [1], "q": "img", "k": "text"}, "patch": [{"region": "img", "src": "E"}]}),
            act({"edges": {"layers": [1]}, "patch": [{"region": "img", "src": "E"}]}))
        res["edges_none_wrist_vs_vl_wrist"] = _maxabs(
            act({"edges": {"layers": [], "q": "img_wrist", "k": "img_front"},
                 "patch": [{"region": "img_wrist", "src": "E"}]}),
            act({"patch": [{"region": "img_wrist", "src": "B"}]}))
        allv = list(range(len(vsa.transformer_blocks)))
        rW = runs_for(binA, {"edges": {"layers": allv, "q": "img_wrist", "k": ["text", "img_front"]},
                             "patch": [{"region": "img_wrist", "src": "E"}]})
        res["edges_all_wrist_from_text_front_vs_A_rel"] = _rel(rW["E"]["v"][:, rW["E"]["R"]["img_wrist"]],
                                                               rW["A"]["v"][:, rW["A"]["R"]["img_wrist"]])
        res["edges_all_wrist_from_text_vs_B_rel"] = _rel(  # wrist still sees B's front: differs from A and B
            runs_for(binA, {"edges": {"layers": allv, "q": "img_wrist", "k": "text"},
                            "patch": [{"region": "img_wrist", "src": "E"}]})["E"]["v"][:, RB["img_wrist"]],
            runs["B"]["v"][:, RB["img_wrist"]])
        rF = runs_for(binA, {"edges": {"layers": allv, "q": "img_front", "k": "text"},
                             "patch": [{"region": "img_wrist", "src": "E"}]})
        rF2 = runs_for(binA, {"edges": {"layers": allv, "q": "img_front", "k": ["text", "img_wrist"]},
                              "patch": [{"region": "img_front", "src": "E"}]})
        res["edges_all_front_from_text_wrist_vs_A_rel"] = _rel(rF2["E"]["v"][:, rF2["E"]["R"]["img_front"]],
                                                               rF2["A"]["v"][:, rF2["A"]["R"]["img_front"]])
        res["edges_frzAT_front_vs_A_rel"] = _rel(rF["E"]["v"][:, rF["E"]["R"]["img_front"]],
                                                 rF["A"]["v"][:, rF["A"]["R"]["img_front"]])
        # structural: image features (layer 16) of A and B are equal (causal backbone, images first)
        res["img_feat_A_vs_B"] = _maxabs(runs["A"]["f"][:, RA["img"]], runs["B"]["f"][:, RB["img"]])
        res["wrap_feat_A_vs_B"] = _maxabs(runs["A"]["f"][:, RA["wrap"]], runs["B"]["f"][:, RB["wrap"]])
        res["img_vl_A_vs_B_rel"] = _rel(runs["B"]["v"][:, RB["img"]], runs["A"]["v"][:, RA["img"]])
        res["n_tokens"] = {X: int(r["f"].shape[1]) for X, r in runs.items()}
        res["n_instr"] = {X: int(len(r["R"]["instr"])) for X, r in runs.items()}
        if len(RA["instr"]) == len(RB["instr"]) and runs["A"]["f"].shape == runs["B"]["f"].shape:
            res["rot_Qeye_vs_kv_instr"] = _rot_eye(act, {"patch": [{"region": "instr", "src": "rot"}]},
                                                   {"patch": [{"region": "instr", "src": "B"}]})
            res["resid_s0_end_vs_baseB"] = _maxabs(act({"resid": {"s": 0, "e": n_lm - 1}, "base": "E",
                                                        "patch": []}), b0)
            res["resid_s16_vs_feat_instr"] = _maxabs(
                act({"resid": {"s": n_lm, "e": n_lm}, "base": "E", "patch": []}),
                act({"stage": "feat", "patch": [{"region": "instr", "src": "B"}]}))
        if getattr(pol, "_sc_alt", None) is not None:
            res["rs_text_C_rel"] = _rel(act({"base": "B", "patch": [{"region": "text", "src": "C"}]}), b0, b0 - a0)
        return res

    def get_action(inputs: dict, options: Any = None, *, noise: Any = None) -> Any:
        if options is not None:
            log.tick(False)
            return orig(inputs, options, noise=noise)
        binA, ain = gm.prepare_input(inputs)
        if spec.get("check") and log.n < int(spec.get("check_calls", 2)):
            with torch.no_grad():
                log.extra.setdefault("checks", []).append(checks(inputs, binA, ain))
            log.tick(False)
            return orig(inputs, None, noise=noise)
        if not _when_ok(spec):
            log.tick(False)
            return orig(inputs, None, noise=noise)
        runs = runs_for(binA, spec)
        P = P_of(runs, spec)
        log.tick(True, n_ctx=int(P["enc"].shape[1]))
        return run_with(runs["A"], ain, P, noise)

    gm.get_action = get_action


# ------------------------------------------------------------------------------------------ MolmoAct2


def molmoact2_regions(ids: Any, tt: Any, enc: Any, tok: Any) -> dict:
    ids_l = ids.tolist()
    n = len(ids_l)
    tid = tok.convert_tokens_to_ids
    img = torch.nonzero(tt).flatten()
    u = next(i for i in range(int(img[-1]) + 1, n) if ids_l[i] == tid("<|im_start|>"))
    s_setup = ids_l.index(tid("<setup_start>"))
    post0 = s_setup - 4  # " The setup is"
    assert tok.decode([ids_l[post0]]) == " The" and tok.decode(ids_l[u + 3:u + 7]) == "The task is to"
    st0, st1 = ids_l.index(tid("<state_start>")), ids_l.index(tid("<state_end>"))
    valid = torch.nonzero(enc).flatten().tolist()
    last = valid[-1]
    tail0 = next(i for i in range(st1, n) if tok.decode([ids_l[i]]) == " Given")

    def rng(a: int, b: int) -> list:
        return [i for i in range(a, b + 1) if enc[i]]

    post = rng(post0 - 1, last)  # everything after the instruction words ("." first)
    state, tail = rng(st0, st1), rng(tail0, last)
    drop = set(state) | set(tail)
    r = {"all": valid, "img": [i for i in img.tolist() if enc[i]], "text": rng(u, last), "pre": rng(u, u + 6),
         "instr": rng(u + 7, post0 - 2), "post": post, "setup": [i for i in post if i not in drop], "state": state,
         "tail": tail}
    return {k: torch.tensor(v, device=ids.device, dtype=torch.long) for k, v in r.items()}


VLM_KEYS = ("input_ids", "pixel_values", "image_token_pooling", "image_grids", "image_num_crops", "pixel_values_videos",
            "video_token_pooling", "video_grids", "attention_mask", "position_ids", "token_type_ids")


def _attach_molmoact2(pol: Any, spec: dict, log: Log) -> None:
    import torch.nn.functional as F  # noqa: N812
    from huggingface_hub import snapshot_download
    from transformers import AttentionInterface, AutoTokenizer
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface

    from lerobot.policies.molmoact2.molmoact2_hf_model.modeling_molmoact2 import (
        eager_attention_forward,
        repeat_kv,
    )

    tok = AutoTokenizer.from_pretrained(snapshot_download("allenai/MolmoAct2-LIBERO"), trust_remote_code=True)
    bb = pol._backbone()
    ae = bb._require_action_expert()
    n_layers = len(ae.blocks)
    orig = pol.predict_action_chunk
    llm = next(m for m in bb.modules() if type(m).__name__ == "MolmoAct2TextModel")
    blocks = llm.blocks[: llm.config.num_hidden_layers]
    assert len(blocks) == n_layers
    att_cfg = blocks[0].self_attn.config
    assert att_cfg is llm.config, "text attention config is not the text model's config"
    base_impl = att_cfg._attn_implementation
    n_steps_cfg = int(bb.config.flow_matching_num_steps)
    E_ST: dict[str, Any] = {}
    ST: dict[str, Any] = {"k": 0, "P": None}

    def edge_attn(module: Any, query: Any, key: Any, value: Any, attention_mask: Any, dropout: float = 0.0,
                  scaling: float = 1.0, **kw: Any) -> tuple[Any, Any]:
        """The model's own attention branch for every row (sdpa as in MolmoAct2Attention, or its eager); at the edge
        layers the post queries are recomputed over [own keys outside the instruction side; A's instruction side]."""
        if base_impl == "sdpa":
            out = F.scaled_dot_product_attention(query, repeat_kv(key, module.num_key_value_groups),
                                                 repeat_kv(value, module.num_key_value_groups),
                                                 attn_mask=attention_mask, dropout_p=0.0,
                                                 is_causal=attention_mask is None).transpose(1, 2).contiguous()
            w = None
        else:
            out, w = eager_attention_forward(module, query, key, value, attention_mask, scaling=scaling)
        L = module.layer_idx
        if L not in E_ST["layers"]:
            return out, w
        G, qpos = E_ST["G"], E_ST["Pq"]
        kA, vA = E_ST["kvA"][L]
        own = torch.ones(key.shape[2], dtype=torch.bool, device=key.device)
        own[G] = False
        pos_own = torch.nonzero(own).flatten()
        if attention_mask is None:
            vis_own = pos_own[None, :] <= qpos[:, None]
        else:
            m = attention_mask[0, 0][qpos][:, pos_own]
            vis_own = m if m.dtype == torch.bool else (m == 0)
        vis = torch.cat([vis_own, torch.ones(len(qpos), kA.shape[2], dtype=torch.bool, device=key.device)], 1)
        kk = repeat_kv(torch.cat([key[:, :, own], kA.to(key.dtype)], 2), module.num_key_value_groups)
        vv = repeat_kv(torch.cat([value[:, :, own], vA.to(value.dtype)], 2), module.num_key_value_groups)
        o = F.scaled_dot_product_attention(query[:, :, qpos], kk, vv, attn_mask=vis[None, None], dropout_p=0.0,
                                           scale=scaling).transpose(1, 2)
        out = out.clone()
        out[:, qpos] = o.to(out.dtype)
        return out, w

    AttentionInterface.register("p48edge", edge_attn)
    AttentionMaskInterface.register("p48edge", ALL_MASK_ATTENTION_FUNCTIONS[base_impl])

    def enc_mask(mi: dict) -> Any:
        if getattr(pol, "_checkpoint_action_mode", None) is not None:
            return pol._encoder_attention_mask_for_action_expert(input_ids=mi.get("input_ids"),
                                                                 attention_mask=mi.get("attention_mask"))
        return bb._get_encoder_attention_mask(mi["input_ids"], mi.get("attention_mask"))

    def vlm(batch: dict, edge: dict | None = None, hooks: list | None = None) -> dict:
        mi = pol._model_inputs(batch)
        if edge is not None:
            E_ST.update(edge)
            att_cfg._attn_implementation = "p48edge"
        try:
            out = bb(**{k: mi.get(k) for k in VLM_KEYS}, use_cache=True)
        finally:
            att_cfg._attn_implementation = base_impl
            for h in hooks or []:
                h.remove()
        raw = bb._extract_kv_states(out.past_key_values)
        enc = enc_mask(mi)
        R = molmoact2_regions(mi["input_ids"][0], batch["token_type_ids"][0], enc[0], tok)
        return {"raw": raw, "enc": enc[0], "R": R, "mi": mi}

    def rec_hooks(idx: Any, rec: dict) -> list:
        hs = []
        for L, blk in enumerate(blocks):
            def hk(mod: Any, args: Any, kwargs: Any, L: int = L) -> None:
                rec[L] = (args[0] if args else kwargs["hidden_states"])[:, idx].detach().clone()
            hs.append(blk.register_forward_pre_hook(hk, with_kwargs=True))
        return hs

    def inj_hooks(idx: Any, s: int, e: int, recA: dict, recB: dict) -> list:
        def mk(L: int, rec: dict) -> Any:
            def hk(mod: Any, args: Any, kwargs: Any) -> Any:
                h = (args[0] if args else kwargs["hidden_states"]).clone()
                h[:, idx] = rec[L].to(h.dtype)
                if args:
                    return (h, *args[1:]), kwargs
                return args, {**kwargs, "hidden_states": h}
            return hk
        hs = [blocks[s].register_forward_pre_hook(mk(s, recB), with_kwargs=True)]
        if e + 1 < n_layers:
            hs.append(blocks[e + 1].register_forward_pre_hook(mk(e + 1, recA), with_kwargs=True))
        return hs

    def heads(x: Any) -> Any:  # (1, T, H*d) → (1, H, T, d)
        return x.view(1, x.shape[1], llm.config.num_key_value_heads, -1).transpose(1, 2)

    def runs_for(batch: dict, sp: dict) -> dict:
        need = needed_runs(sp)
        batches = {"A": batch}
        if "B" in need:
            batches["B"] = pol._sc_src
        if "C" in need:
            batches["C"] = pol._sc_alt
        resid = sp.get("resid")
        runs: dict[str, dict] = {}
        if resid is None:
            for X, b in batches.items():
                runs[X] = vlm(b)
        else:
            pa, pb = vlm(batches["A"]), vlm(batches["B"])
            ia, ib = pa["R"]["instr"], pb["R"]["instr"]
            assert len(ia) == len(ib) and pa["enc"].shape == pb["enc"].shape, "resid needs equal token counts"
            recA, recB = {}, {}
            runs["A"] = vlm(batches["A"], hooks=rec_hooks(ia, recA))
            runs["B"] = vlm(batches["B"], hooks=rec_hooks(ib, recB))
            if "C" in batches:
                runs["C"] = vlm(batches["C"])
            runs["E"] = vlm(batches["A"], hooks=inj_hooks(ia, int(resid["s"]), int(resid["e"]), recA, recB))
        if sp.get("edges") is not None:
            RA, RB = runs["A"]["R"], runs["B"]["R"]
            GA, GB = torch.cat([RA["pre"], RA["instr"]]), torch.cat([RB["pre"], RB["instr"]])
            edge = {"layers": set(sp["edges"]["layers"]), "G": GB, "Pq": RB["post"],
                    "kvA": {L: (heads(k[:, GA]), heads(v[:, GA])) for L, (k, v) in enumerate(runs["A"]["raw"])}}
            runs["E"] = vlm(batches["B"], edge=edge)
        return runs

    def P_of(runs: dict, sp: dict) -> dict:
        """Per-layer projected expert context and additive masks for the patched steps."""
        base = sp.get("base", "A")
        layers = set(sp["layers"]) if sp.get("layers") is not None else set(range(n_layers))
        part = sp.get("part", "kv")
        plan = make_plan({X: r["R"] for X, r in runs.items()}, {X: int(r["enc"].shape[0]) for X, r in runs.items()},
                         sp)
        maskP = gather_flags(plan, {X: r["enc"].bool() for X, r in runs.items()})
        seed = int(sp.get("rot_seed", 1))
        rb = runs[base]
        raw, masks = [], []
        for L in range(n_layers):
            if L not in layers:
                raw.append(rb["raw"][L])
                masks.append(rb["enc"].bool())
            elif part == "kv":
                d = rb["raw"][L][0].shape[-1]
                kc = gather(plan, lambda X, i, L=L: runs[X]["raw"][L][0][:, i],
                            rot=lambda a, b, L=L: rot_mix(a, b, _rotation(seed + 10**6, L, d)))
                vc = gather(plan, lambda X, i, L=L: runs[X]["raw"][L][1][:, i],
                            rot=lambda a, b, L=L: rot_mix(a, b, _rotation(seed, L, d)))
                raw.append((kc, vc))
                masks.append(maskP)
            else:
                kk, vv = rb["raw"][L][0].clone(), rb["raw"][L][1].clone()
                for p in sp.get("patch", []):
                    rs = runs[p["src"]]
                    ib, isrc = rb["R"][p["region"]], rs["R"][p["region"]]
                    assert len(ib) == len(isrc), "k / v only: aligned positions"
                    if part == "k":
                        kk[:, ib] = rs["raw"][L][0][:, isrc]
                    else:
                        vv[:, ib] = rs["raw"][L][1][:, isrc]
                raw.append((kk, vv))
                masks.append(rb["enc"].bool())
        kv = ae._prepare_kv_context(raw)
        dt = kv[0][0].dtype
        am = [ae._build_cross_attention_mask(m[None], 1, dt) for m in masks]
        steps = set(sp["steps"]) if sp.get("steps") is not None else set(range(n_steps_cfg))
        return {"kv": kv, "masks": am, "steps": steps, "n": int(maskP.shape[0])}

    fwc = ae.forward_with_context

    def fwc_layers(actions: Any, timesteps: Any, context: Any, modulation: Any, P: dict) -> Any:
        """ActionExpert.forward_with_context with per-layer context K/V and masks (everything else from context)."""
        if modulation is None:
            conditioning = ae._time_conditioning(timesteps)
            block_mods: Any = [None] * len(ae.blocks)
            final_mod = None
        else:
            conditioning = modulation.conditioning
            block_mods, final_mod = modulation.block_modulations, modulation.final_modulation
        x = ae.action_embed(actions)
        if context.valid_action is not None:
            x = x * context.valid_action
        for L, (block, bm) in enumerate(zip(ae.blocks, block_mods, strict=False)):
            x = block(x, conditioning, cross_kv=P["kv"][L], self_attn_mask=context.self_mask,
                      attn_mask=P["masks"][L], is_causal=ae.config.causal_attn, modulation=bm,
                      rope_cache=context.rope_cache)
            if context.valid_action is not None:
                x = x * context.valid_action
        out = ae.final_layer(x, conditioning, modulation=final_mod)
        if context.valid_action is not None:
            out = out * context.valid_action
        return out

    def fwc_wrap(actions: Any, timesteps: Any, *, context: Any, modulation: Any = None) -> Any:
        k = ST["k"]
        ST["k"] += 1
        P = ST["P"]
        if P is None or k not in P["steps"]:
            return fwc(actions, timesteps, context=context, modulation=modulation)
        return fwc_layers(actions, timesteps, context, modulation, P)

    ae.forward_with_context = fwc_wrap

    def generate(batch: dict, runA: dict, P: dict | None, noise: Any, generator: Any, num_steps: Any) -> Any:
        """The model's own continuous generation from A's VLM K/V; P replaces the expert context at P["steps"]."""
        ST["k"], ST["P"] = 0, P
        try:
            acts = bb.generate_actions_from_inputs(**runA["mi"], encoder_kv_states=runA["raw"],
                                                   encoder_attention_mask=runA["enc"][None],
                                                   action_dim_is_pad=batch.get("action_dim_is_pad"),
                                                   action_horizon=pol._generation_action_horizon(),
                                                   num_steps=num_steps, generator=generator, noise=noise)
        finally:
            ST["P"] = None
        return acts[:, : pol.config.n_action_steps, : pol._output_action_dim(batch)].to(torch.float32)

    def depth_free(runA: dict) -> bool:
        g, dm = bb._depth_gate_from_condition(input_ids=runA["mi"]["input_ids"],
                                              encoder_attention_mask=runA["enc"][None], layer_kv_states=runA["raw"])
        return g is None or dm is None

    def checks(batch: dict, num_steps: Any) -> dict:
        device = next(pol.parameters()).device
        noise = torch.randn((1, pol._generation_action_horizon(), int(bb.config.max_action_dim)), device=device,
                            dtype=ae.action_embed.weight.dtype, generator=torch.Generator(device).manual_seed(0))
        res: dict = {"base_impl": base_impl}
        a0 = orig(batch, noise=noise)
        b0 = orig(pol._sc_src, noise=noise)
        res["dA_B"] = _rel(b0, a0)

        def act(sp: dict) -> Any:
            runs = runs_for(batch, sp)
            return generate(batch, runs["A"], P_of(runs, sp), noise, None, num_steps)

        runs = runs_for(batch, {"patch": [{"region": "img", "src": "B"}]})
        RA, RB = runs["A"]["R"], runs["B"]["R"]
        res["depth_free"] = depth_free(runs["A"])
        res["nopatch_vs_orig"] = _maxabs(generate(batch, runs["A"], None, noise, None, num_steps), a0)
        res["selfpatch_regions"] = _maxabs(act({"patch": [{"region": r, "src": "A"} for r in
                                                          ("instr", "setup", "state", "tail")]}), a0)
        res["all_from_B_vs_baseB"] = _maxabs(act({"patch": [{"region": "all", "src": "B"}]}), b0)
        res["baseB_nopatch_vs_baseB"] = _maxabs(act({"base": "B", "patch": []}), b0)
        res["union_img_text_vs_baseB"] = _maxabs(act({"patch": [{"region": "img", "src": "B"},
                                                                {"region": "text", "src": "B"}]}), b0)
        res["union_pre_instr_post_vs_kv_text"] = _maxabs(
            act({"patch": [{"region": "pre", "src": "B"}, {"region": "instr", "src": "B"},
                           {"region": "post", "src": "B"}]}),
            act({"patch": [{"region": "text", "src": "B"}]}))
        res["union_setup_state_tail_vs_kv_post"] = _maxabs(
            act({"patch": [{"region": "setup", "src": "B"}, {"region": "state", "src": "B"},
                           {"region": "tail", "src": "B"}]}),
            act({"patch": [{"region": "post", "src": "B"}]}))
        res["steps_none_vs_A"] = _maxabs(act({"patch": [{"region": "all", "src": "B"}], "steps": []}), a0)
        res["layers_none_vs_A"] = _maxabs(act({"patch": [{"region": "all", "src": "B"}], "layers": []}), a0)
        res["kpart_self_vs_A"] = _maxabs(act({"patch": [{"region": "post", "src": "A"}], "part": "k"}), a0)
        res["edges_none_E_post_vs_kv_post"] = _maxabs(act({"edges": {"layers": []},
                                                          "patch": [{"region": "post", "src": "E"}]}),
                                                     act({"patch": [{"region": "post", "src": "B"}]}))
        res["rs_CeqB_vs_baseB"] = _maxabs(_alt_is_src(pol, act, {"base": "B",
                                                                 "patch": [{"region": "post", "src": "C"}]}), b0)
        GB = torch.cat([RB["pre"], RB["instr"]])
        own = {"layers": set(range(n_layers)), "G": GB, "Pq": RB["post"],
               "kvA": {L: (heads(k[:, GB]), heads(v[:, GB])) for L, (k, v) in enumerate(runs["B"]["raw"])}}
        eB = vlm(pol._sc_src, edge=own)
        res["edges_all_selfB_vs_B_rel"] = max(_rel(eB["raw"][L][j], runs["B"]["raw"][L][j])
                                              for L in range(n_layers) for j in (0, 1))
        if len(RA["instr"]) == len(RB["instr"]):
            rE = runs_for(batch, {"edges": {"layers": list(range(n_layers))}, "patch": [{"region": "post", "src": "E"}]})
            res["edges_all_post_vs_A_rel"] = max(_rel(rE["E"]["raw"][L][j][:, RB["post"]],
                                                      rE["A"]["raw"][L][j][:, RA["post"]])
                                                 for L in range(n_layers) for j in (0, 1))
        res["img_kv_A_vs_B_rel"] = max(_rel(runs["B"]["raw"][L][j][:, RB["img"]], runs["A"]["raw"][L][j][:, RA["img"]])
                                       for L in range(n_layers) for j in (0, 1))
        res["first_valid"] = {X: int(r["R"]["all"][0]) for X, r in runs.items()}
        res["img_kv_A_vs_B"] = max(_maxabs(runs["A"]["raw"][L][j][:, RA["img"]], runs["B"]["raw"][L][j][:, RB["img"]])
                                   for L in range(n_layers) for j in (0, 1))
        res["pre_kv_A_vs_B"] = max(_maxabs(runs["A"]["raw"][L][j][:, RA["pre"]], runs["B"]["raw"][L][j][:, RB["pre"]])
                                   for L in range(n_layers) for j in (0, 1))
        res["n_tokens"] = {X: int(r["enc"].shape[0]) for X, r in runs.items()}
        res["n_instr"] = {X: int(len(r["R"]["instr"])) for X, r in runs.items()}
        if len(RA["instr"]) == len(RB["instr"]) and runs["A"]["enc"].shape == runs["B"]["enc"].shape:
            res["rot_Qeye_vs_kv_instr"] = _rot_eye(act, {"patch": [{"region": "instr", "src": "rot"}]},
                                                   {"patch": [{"region": "instr", "src": "B"}]})
            res["resid_s0_end_vs_baseB"] = _maxabs(act({"resid": {"s": 0, "e": n_layers - 1}, "base": "E",
                                                        "patch": []}), b0)
        if getattr(pol, "_sc_alt", None) is not None:
            res["rs_post_C_rel"] = _rel(act({"base": "B", "patch": [{"region": "post", "src": "C"}]}), b0, b0 - a0)
        return res

    def chunk(batch: dict, *, noise: Any = None, **kw: Any) -> Any:
        if kw.get("inference_action_mode") not in (None, "continuous") or pol._rtc_enabled():
            log.tick(False)
            return orig(batch, noise=noise, **kw)
        num_steps = kw.get("num_steps", getattr(pol.config, "num_inference_steps", None))
        if spec.get("check") and log.n < int(spec.get("check_calls", 2)):
            with torch.inference_mode(), pol._autocast_context():
                log.extra.setdefault("checks", []).append(checks(batch, num_steps))
            log.tick(False)
            return orig(batch, noise=noise, **kw)
        if not _when_ok(spec):
            log.tick(False)
            return orig(batch, noise=noise, **kw)
        device = next(pol.parameters()).device
        generator = kw.get("generator") or pol._rollout_generator_for_inputs(batch, batch_size=1, device=device)
        with torch.inference_mode(), pol._autocast_context():
            runs = runs_for(batch, spec)
            if log.n == 0:
                assert depth_free(runs["A"]), "depth gate active: the patched contexts would skip it"
            P = P_of(runs, spec)
            log.tick(True, n_ctx=P["n"])
            return generate(batch, runs["A"], P, noise, generator, num_steps)

    pol.predict_action_chunk = chunk
