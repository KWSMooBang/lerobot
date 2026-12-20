"""Open-loop activation patching on the VLABench layout-swap counterfactuals (T092).

One policy call at the episode's first frame (as arXiv 2610.20750 Sec. 2.2). For an ordered pair (original o,
counterfactual c) of a scene (vlabench_swap.py: kinds A / B / C) the prefix of o is computed with some activations
taken from c's prefix (c = other images and / or other instruction), the action expert then denoises with fixed
noises, and

    E = <tau_patch - tau_o, tau_ref - tau_o> / ||tau_ref - tau_o||^2

with tau = the 10 absolute end-effector positions of the chunk (xyz), tau_o / tau_ref the unpatched outputs of o and
of ref = (o's layout, the other object named): E = 1 is a full redirect to the other object's location, 0 none.

Condition families (a condition = one patched forward; many are batched in one prefix pass):
  ae    : the keys/values the action expert READS at a region × layer set are c's (the VLM itself runs on o).
  kvin  : inside the VLM, the key/value projections (k_proj / v_proj outputs, before RoPE) at a region × layer set
          are c's, so every query of those layers reads c's tokens there; with "pin" the keys/values the expert
          reads at given regions are reset to o's clean pass afterwards (the effect then has to travel through
          other positions' residual streams).
  resid : the residual stream entering VLM layer l at a region is c's.
Regions: text (the prompt's valid tokens, <bos> and "\\n" included; needs equal token counts), cam1 = image
(camera 2, front), cam2 = second_image (camera 0, side), cam3 = wrist, img = all three, all.

  run       : scenes/*.npz × kinds × conditions -> rows/<scene>.jsonl (one row per ordered pair × condition × noise)
  summarize : mean E per kind × condition (scenes with ||tau_ref - tau_o|| >= --min-sep) -> summary.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vlabench_common as vc  # noqa: E402

N_LAYERS = 18
N_IMG = 256
CAMS = ("cam1", "cam2", "cam3")
SINGLE = [[L] for L in range(N_LAYERS)]
WIN3 = [list(range(s, s + 3)) for s in range(N_LAYERS - 2)]
UPTO = [list(range(e + 1)) for e in range(N_LAYERS)]  # layers 0..e
FROM = [list(range(s, N_LAYERS)) for s in range(N_LAYERS)]  # layers s..17
ALL = list(range(N_LAYERS))


def lname(layers: list[int]) -> str:
    return f"L{layers[0]}" if len(layers) == 1 else f"L{layers[0]}-{layers[-1]}"


# ------------------------------------------------------------------------------------------------ conditions


def conditions(kind: str, equal_len: bool) -> list[dict[str, Any]]:
    """the condition list of one ordered pair; every condition: {"name", "fam", "ae", "kvin", "resid", "pin"}.
    `equal_len`: o and c's prompts have the same token count (always for kind C), so text can be taken from c.
    Pins reset to o's own clean pass and need no equal length."""
    out: list[dict[str, Any]] = []
    eq = equal_len or kind == "C"

    def add(name: str, fam: str, **kw: Any) -> None:
        out.append({"name": name, "fam": fam, "ae": kw.get("ae", []), "kvin": kw.get("kvin", []),
                    "resid": kw.get("resid", []), "pin": kw.get("pin", [])})

    # Q1: which keys/values the action expert reads carry the difference (region × layer)
    if eq:
        add("ae all ALL", "ae", ae=[("all", ALL)])
    for r in ["img", *CAMS] + (["text"] if eq else []):
        for ls in [ALL, *WIN3, *SINGLE]:
            add(f"ae {r} {lname(ls)}", "ae", ae=[(r, ls)])
    for r in CAMS:  # leave one camera out (the other two patched at every layer)
        add(f"ae img-{r} ALL", "ae", ae=[(x, ALL) for x in CAMS if x != r])
    if eq and kind == "B":
        # Q2: the instruction is not read directly — at which VLM layers does it reach the image tokens
        pin_t = [("text", ALL)]
        for ls in [*SINGLE, *WIN3, *UPTO, *FROM]:
            add(f"kvin text {lname(ls)} pin text", "q2", kvin=[("text", ls)], pin=pin_t)
        for L in range(1, N_LAYERS):
            add(f"resid img @{L} pin text", "q2", resid=[("img", L)], pin=pin_t)
        for r in CAMS:  # which view receives it: text kv from c inside the VLM, the expert reads c's view r only
            add(f"kvin text ALL pin text+img-{r}", "q2",
                kvin=[("text", ALL)], pin=[("text", ALL)] + [(x, ALL) for x in CAMS if x != r])
    # Q3: one view's information reaching the expert through the other tokens: c's view j inside the VLM, the
    # expert reads o's view j and o's text
    for j in CAMS:
        pin_j = [(j, ALL), ("text", ALL)]
        for ls in [*SINGLE, *WIN3, *UPTO, *FROM]:
            add(f"kvin {j} {lname(ls)} pin {j}", "q3", kvin=[(j, ls)], pin=pin_j)
        for i in CAMS:  # destination: the expert reads only view i of the patched pass (o's everywhere else)
            if i != j:
                add(f"kvin {j} ALL dest {i}", "q3", kvin=[(j, ALL)], pin=[(x, ALL) for x in ("text", *CAMS) if x != i])
    return out


# ------------------------------------------------------------------------------------------------ the model


class OpenLoop:
    def __init__(self, dtype: str = "bf16", device: str = "cuda") -> None:
        from vlabench_policy import VLABenchPi05

        self.pol = VLABenchPi05("primitive", device, dtype)
        self.policy = self.pol.policy
        self.model = self.policy.model
        self.pwe = self.model.paligemma_with_expert
        self.lm = self.pwe.paligemma.model.language_model
        self.mode: dict[str, Any] = {"m": None}
        self.rec: dict[str, dict[int, torch.Tensor]] = {}
        self.masks: dict[str, dict[int, torch.Tensor]] = {}
        self.src: dict[str, dict[int, torch.Tensor]] = {}
        for L, layer in enumerate(self.lm.layers):
            layer.register_forward_pre_hook(self._pre(L), with_kwargs=True)
            layer.self_attn.k_proj.register_forward_hook(self._proj("k", L))
            layer.self_attn.v_proj.register_forward_hook(self._proj("v", L))

    # hooks: "record" stores; "patch" replaces at per-sample masks from the recorded source (batch 1, broadcast)
    def _pre(self, L: int) -> Any:
        def hook(_m: Any, args: tuple, kwargs: dict) -> Any:
            h = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            if self.mode["m"] == "record":
                self.rec.setdefault("resid", {})[L] = h.detach().clone()
            elif self.mode["m"] == "patch" and L in self.masks.get("resid", {}):
                m = self.masks["resid"][L][..., None]
                h = torch.where(m, self.src["resid"][L].to(h.dtype), h)
                if "hidden_states" in kwargs:
                    return args, {**kwargs, "hidden_states": h}
                return (h, *args[1:]), kwargs
            return None

        return hook

    def _proj(self, which: str, L: int) -> Any:
        def hook(_m: Any, _inp: tuple, out: Any) -> Any:
            if self.mode["m"] == "record":
                self.rec.setdefault(which, {})[L] = out.detach().clone()
            elif self.mode["m"] == "patch" and L in self.masks.get(which, {}):
                m = self.masks[which][L][..., None]
                return torch.where(m, self.src[which][L].to(out.dtype), out)
            return None

        return hook

    def inputs(self, images: tuple, text: str) -> tuple:
        b = self.pol.batch(images, text)
        imgs, img_masks = self.policy._preprocess_images(b)
        return imgs, img_masks, b["observation.language.tokens"], b["observation.language.attention_mask"]

    @torch.no_grad()
    def prefix(self, inp: tuple, n: int = 1) -> tuple[Any, Any, Any]:
        """(cache, pad mask, att mask) of the prefix pass for inp repeated n times (hooks act per self.mode)."""
        from lerobot.policies.common.vla_utils import make_att_2d_masks

        imgs, img_masks, tokens, masks = inp
        if n > 1:
            imgs, img_masks = [x.expand(n, *x.shape[1:]) for x in imgs], [x.expand(n) for x in img_masks]
            tokens, masks = tokens.expand(n, -1), masks.expand(n, -1)
        m = self.model
        embs, pad, att = m.embed_prefix(imgs, img_masks, tokens, masks)
        a2 = make_att_2d_masks(pad, att)
        m4 = m._prepare_attention_masks_4d(a2, dtype=embs.dtype if m.use_typed_attention_masks else None)
        self.lm.config._attn_implementation = "eager"
        _, cache = self.pwe.forward(attention_mask=m4, position_ids=torch.cumsum(pad, dim=1) - 1,
                                    past_key_values=None, inputs_embeds=[embs, None], use_cache=True)
        return cache, pad, att

    @torch.no_grad()
    def expert(self, layers: list[tuple[Any, Any]], pad: Any, att: Any, noise: Any) -> np.ndarray:
        """normalized action chunks (B, 10, 7) from given per-layer (keys, values) and prefix masks."""
        from transformers.cache_utils import DynamicCache

        m = self.model
        cache = DynamicCache(tuple((k, v, None) for k, v in layers))
        embs = torch.zeros(pad.shape[0], pad.shape[1], 1, device=pad.device, dtype=layers[0][0].dtype)

        @contextmanager
        def override() -> Any:
            orig_e, orig_f = m.embed_prefix, self.pwe.forward

            def emb(*_a: Any, **_k: Any) -> Any:
                return embs, pad, att

            def fwd(*a: Any, **kw: Any) -> Any:
                if kw.get("inputs_embeds") is not None and kw["inputs_embeds"][1] is None:
                    return None, cache
                return orig_f(*a, **kw)

            m.embed_prefix, self.pwe.forward = emb, fwd
            try:
                yield
            finally:
                del m.embed_prefix, self.pwe.forward

        imgs = [torch.zeros(1)]  # unused (embed_prefix is overridden)
        tokens = torch.zeros(pad.shape[0], 1, dtype=torch.long, device=pad.device)
        with override():
            out = m.sample_actions(imgs, [torch.ones(1)], tokens, tokens.bool(), noise=noise)
        return out.float().cpu().numpy()[..., : vc_action_dim()]


def vc_action_dim() -> int:
    from vlabench_policy import ACTION_DIM

    return ACTION_DIM


def region_mask(name: str, pad: torch.Tensor) -> torch.Tensor:
    """(Lp,) bool over the prefix of one sample (pad = that sample's pad mask; images first, then text)."""
    lp = pad.shape[-1]
    m = torch.zeros(lp, dtype=torch.bool, device=pad.device)
    if name in CAMS:
        i = CAMS.index(name)
        m[i * N_IMG:(i + 1) * N_IMG] = True
    elif name == "img":
        m[: 3 * N_IMG] = True
    elif name == "text":
        m[3 * N_IMG:] = True
    elif name == "all":
        m[:] = True
    else:
        raise ValueError(name)
    return m & pad.bool()


# ------------------------------------------------------------------------------------------------ run


def taus(norm: np.ndarray, pol: Any, state: np.ndarray) -> np.ndarray:
    """(..., 10, 3) absolute ee positions of normalized chunks."""
    return (pol.unnormalize(norm)[..., :3] + state[:3])


def run_pair(ol: OpenLoop, o: tuple, c: tuple, conds: list[dict], noise: torch.Tensor, chunk: int) -> np.ndarray:
    """normalized chunks (n_cond, n_noise, 10, 7)."""
    k = noise.shape[0]
    ol.mode["m"] = "record"
    ol.rec = {}
    cache_c, pad_c, _ = ol.prefix(c)
    src = ol.rec
    ol.rec = {}
    cache_o, pad_o, att_o = ol.prefix(o)
    ol.mode["m"] = None
    lc = [(x[0], x[1]) for x in cache_c]
    lo = [(x[0], x[1]) for x in cache_o]
    pad1 = pad_o[0]
    regs = {r: region_mask(r, pad1) for r in ("img", *CAMS, "text", "all")}
    regs_c_ok = set(regs) if bool((pad_c == pad_o).all()) else {"img", *CAMS}
    out = np.zeros((len(conds), k, 10, vc_action_dim()), np.float32)
    for s in range(0, len(conds), chunk):
        cs = conds[s:s + chunk]
        b = len(cs)
        need_vlm = any(cd["kvin"] or cd["resid"] for cd in cs)
        if need_vlm:
            masks: dict[str, dict[int, torch.Tensor]] = {"k": {}, "v": {}, "resid": {}}
            for i, cd in enumerate(cs):
                for r, ls in cd["kvin"]:
                    assert r in regs_c_ok, (r, cd["name"])
                    for L in ls:
                        for w in ("k", "v"):
                            masks[w].setdefault(L, torch.zeros(b, pad1.shape[0], dtype=torch.bool, device=pad1.device))
                            masks[w][L][i] |= regs[r]
                for r, L in cd["resid"]:
                    assert r in regs_c_ok, (r, cd["name"])
                    masks["resid"].setdefault(L, torch.zeros(b, pad1.shape[0], dtype=torch.bool, device=pad1.device))
                    masks["resid"][L][i] |= regs[r]
            ol.masks, ol.src = masks, src
            ol.mode["m"] = "patch"
            cache_p, _, _ = ol.prefix(o, b)
            ol.mode["m"] = None
            ol.masks = {}
            lp = [(x[0], x[1]) for x in cache_p]
        else:
            lp = [(x[0].expand(b, *x[0].shape[1:]), x[1].expand(b, *x[1].shape[1:])) for x in lo]
        layers = []
        for L in range(N_LAYERS):
            ae = torch.zeros(b, pad1.shape[0], dtype=torch.bool, device=pad1.device)
            pin = torch.zeros_like(ae)
            for i, cd in enumerate(cs):
                for r, ls in cd["ae"]:
                    assert r in regs_c_ok, (r, cd["name"])
                    if L in ls:
                        ae[i] |= regs[r]
                for r, ls in cd["pin"]:
                    if L in ls:
                        pin[i] |= regs[r]
            kk, vv = lp[L]
            mk = ae[:, None, :, None]
            kk = torch.where(mk, lc[L][0], kk)
            vv = torch.where(mk, lc[L][1], vv)
            mp = pin[:, None, :, None]
            kk = torch.where(mp, lo[L][0], kk)
            vv = torch.where(mp, lo[L][1], vv)
            # × noises: row = cond i * k + noise j
            layers.append((kk.repeat_interleave(k, 0), vv.repeat_interleave(k, 0)))
        pad = pad_o.expand(b * k, -1)
        att = att_o.expand(b * k, -1)
        nz = noise.repeat(b, 1, 1)
        res = ol.expert(layers, pad, att, nz)
        out[s:s + b] = res.reshape(b, k, 10, -1)
    return out


def test_conds(conds: list[dict]) -> list[dict]:
    """--test: an unpatched condition (E must be 0), everything from c (E must equal E_c), and a few real ones."""
    none = {"name": "none", "fam": "test", "ae": [], "kvin": [], "resid": [], "pin": []}
    allc = {"name": "vlm all from c", "fam": "test", "ae": [], "kvin": [("all", ALL)], "resid": [("all", 0)], "pin": []}
    pick = [c for c in conds if c["name"] in ("ae all ALL", "ae img ALL", "kvin cam1 L5 pin cam1",
                                              "kvin text L3-5 pin text")]
    return [none, allc, *pick]


def scene_inputs(root: Path, s: dict) -> dict[str, Any]:
    d = np.load(root / "scenes" / f"{s['task']}__e{s['ep']:02d}.npz")
    return {lay: (d[f"{lay}_image"], d[f"{lay}_second_image"], d[f"{lay}_wrist"]) for lay in ("L1", "L2")} | {
        "state": d["L1_ee"]}


PAIRS = {  # ordered (o, c) per kind; an input = (layout, object): "X" / "Y"
    "A": [(("L1", "X"), ("L2", "Y")), (("L2", "Y"), ("L1", "X")), (("L1", "Y"), ("L2", "X")), (("L2", "X"), ("L1", "Y"))],
    "B": [(("L1", "X"), ("L1", "Y")), (("L1", "Y"), ("L1", "X")), (("L2", "X"), ("L2", "Y")), (("L2", "Y"), ("L2", "X"))],
    "C": [(("L1", "X"), ("L2", "X")), (("L2", "X"), ("L1", "X")), (("L1", "Y"), ("L2", "Y")), (("L2", "Y"), ("L1", "Y"))],
}


def run(a: argparse.Namespace) -> None:
    from vlabench_policy import model_state

    root = Path(a.root)
    index = json.loads((root / "scenes.json").read_text())
    (root / "rows").mkdir(exist_ok=True)
    todo = [s for s in index["scenes"] if not a.tasks or s["task"] in a.tasks.split(",")]
    if a.limit:
        todo = todo[: a.limit]
    with ExitStack() as stack:
        if a.device == "cuda":
            vc.gpu_lock(stack, a.gpu)
        ol = OpenLoop(a.dtype, a.device)
        g = torch.Generator().manual_seed(a.seed)
        noise = torch.randn(a.n_noise, 10, 32, generator=g).to(a.device)
        for s in todo:
            tag = f"{s['task']}__e{s['ep']:02d}"
            outp = root / "rows" / f"{tag}.jsonl"
            if outp.exists() and not a.force:
                continue
            t0 = time.time()
            sc = scene_inputs(root, s)
            state = model_state(sc["state"])
            text = {"X": s["text_x"], "Y": s["text_y"]}
            inp = {(lay, ob): ol.inputs(sc[lay], text[ob]) for lay in ("L1", "L2") for ob in ("X", "Y")}
            # unpatched outputs of the four inputs (same noises)
            base = {}
            for key, x in inp.items():
                cache, pad, att = ol.prefix(x)
                base[key] = ol.expert([(l[0].repeat_interleave(a.n_noise, 0), l[1].repeat_interleave(a.n_noise, 0))
                                       for l in cache], pad.expand(a.n_noise, -1), att.expand(a.n_noise, -1), noise)
            tb = {key: taus(v, ol.pol, state) for key, v in base.items()}
            rows = []
            for kind in a.kinds.split(","):
                conds = conditions(kind, s["equal_len"])
                if a.fams:
                    conds = [cd for cd in conds if cd["fam"] in a.fams.split(",")]
                if a.test:
                    conds = test_conds(conds)
                for o, c in PAIRS[kind][: a.pairs]:
                    ref = (o[0], "Y" if o[1] == "X" else "X")
                    to, tr = tb[o], tb[ref]
                    den = np.maximum(((tr - to) ** 2).sum(axis=(1, 2)), 1e-12)
                    sep = np.sqrt(((tr - to) ** 2).sum(-1)).mean(-1)  # mean per-step distance (m)
                    e_c = (((tb[c] - to) * (tr - to)).sum(axis=(1, 2)) / den)
                    res = run_pair(ol, inp[o], inp[c], conds, noise, a.chunk)
                    tp = taus(res, ol.pol, state)
                    e = ((tp - to[None]) * (tr - to)[None]).sum(axis=(2, 3)) / den[None]
                    for i, cd in enumerate(conds):
                        for j in range(a.n_noise):
                            rows.append({"scene": tag, "task": s["task"], "kind": kind, "o": "".join(o), "c": "".join(c),
                                         "cond": cd["name"], "fam": cd["fam"], "noise": j, "E": float(e[i, j]),
                                         "sep": float(sep[j]), "E_c": float(e_c[j])})
            outp.write_text("".join(json.dumps(r) + "\n" for r in rows))
            print(f"{tag}: {len(rows)} rows, {time.time() - t0:.0f}s", flush=True)


def summarize(a: argparse.Namespace) -> None:
    import pandas as pd

    root = Path(a.root)
    df = pd.concat([pd.read_json(f, lines=True) for f in sorted((root / "rows").glob("*.jsonl"))])
    df = df[df["sep"] >= a.min_sep]
    g = df.groupby(["kind", "fam", "cond"])
    out = g["E"].agg(["mean", "sem", "count"]).reset_index()
    out["n_scenes"] = g["scene"].nunique().values
    out.to_csv(root / "summary.csv", index=False)
    pt = df.groupby(["task", "kind", "cond"])["E"].mean().reset_index()
    pt.to_csv(root / "summary_by_task.csv", index=False)
    base = df.drop_duplicates(["scene", "kind", "o", "c", "noise"]).groupby("kind")[["E_c", "sep"]].mean()
    print(base.to_string())
    with pd.option_context("display.max_rows", 400, "display.width", 160):
        print(out.to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--root", required=True)
    r.add_argument("--gpu", type=int, default=1)
    r.add_argument("--dtype", default="bf16")
    r.add_argument("--kinds", default="A,B,C")
    r.add_argument("--fams", default="", help="subset of ae,q2,q3")
    r.add_argument("--tasks", default="")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--n-noise", type=int, default=4)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--chunk", type=int, default=24, help="conditions per batched pass")
    r.add_argument("--force", action="store_true")
    r.add_argument("--device", default="cuda")
    r.add_argument("--test", action="store_true", help="checks only: no patch / everything from c / a few conds")
    r.add_argument("--pairs", type=int, default=4, help="ordered pairs per kind (test: fewer)")
    s = sub.add_parser("summarize")
    s.add_argument("--root", required=True)
    s.add_argument("--min-sep", type=float, default=0.005, help="min mean per-step |tau_ref - tau_o| (m)")
    a = p.parse_args()
    {"run": run, "summarize": summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
