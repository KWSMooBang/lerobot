"""Circuit tracing T102 (stage 40): do cheap KV-cell influence estimators track the cells' causal effect, and what do
the cells hold? (official pi05_libero, LIBERO-PRO Object position frames + clean LIBERO-Object frames, open-loop).

Cell = (VLM layer L ∈ 0..17) × (prefix region R ∈ cam1 agentview · cam2 wrist · instr · textrest) = 72 cells, as in the
masking session's guidance (kvmask/guide_hooks.py: thresh_cols). Per frame (one noise per frame) and per denoising step
k of the frame's own Euler trajectory:

  estimators (unmasked pass, action rows; mean over heads and rows):
    mass   attention mass on R                     vnorm  mean ‖v_j‖ over R (cache values)
    eattn  mass × vnorm (= guide_hooks E, the th05 selection statistic)
    read   ‖Σ_{j∈R} w_j v_j‖ (per head, before o_proj)      oproj  ‖o_proj(Σ_{j∈R} w_j v_j)‖ (what R writes)
    atp    first-order knockout estimate ‖J Δ‖, Δ = the exact change of layer L's attention output when R is masked
           (renormalised softmax), J = ∂v_motion/∂(attention output of L); ‖J Δ‖ by Hutchinson (16 Gaussian probes)
    gxa    RMS over the probes of Σ_{j∈R} ∂f/∂v_j · v_j (gradient × activation on the cache values)
  ground truth (masked attention to R's columns at layer L only, OPENPI mask value, same x_t, same cache):
    gt_step     ‖Δv‖ over the 50×6 motion entries when the cell is masked at step k only
    gt_s59/all  ‖Δa‖ of the final chunk (50×6, and first 10 rows) when masked at steps 5–9 / all steps (own trajectory)
  guidance (th05_p2 = mask every cell with E share ≥ 0.05, ṽ = v + 2 (v − v_masked) on 6 dims, steps 5–9):
    th_sel (k, L, R) selection, dv_th (k, 50, 6) = v − v_masked on the base trajectory, guided final chunk
  features for the decodability probes (step (b)): cache values 2×2-pooled per camera (18 × 2 × 64 × 256),
    instruction-token values (18 × 16 × 256), action-attention-weighted mean value per cell at steps 0 / 5 / 9.

Usage (sc-layout venv):
  python phase40_influence.py run --frames <phase40/frames_pos_object> --clean-root <phase30> --out <dir> --gpu 5
         [--src pro,clean] [--limit-eps 1 --limit-calls 2] [--shard 0/1]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE.parent), str(HERE.parent / "sae")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import numpy as np  # noqa: E402

N_LAYERS = 18
REGIONS = ("cam1", "cam2", "instr", "textrest")
N_IMG = 256
EST = ("mass", "vnorm", "eattn", "read", "oproj", "atp", "gxa")
N_PROBE = 16
THRESH, W_GUIDE, GUIDE_STEPS, DIMS = 0.05, 2.0, (5, 6, 7, 8, 9), 6
FEAT_STEPS = (0, 5, 9)
CALL_EVERY = 10  # policy calls of the PRO run (n_action_steps 10); clean frames: the calls at t % 10 == 0


def seed_of(*parts: Any) -> int:
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:8], "little") & (2**63 - 1)


def text_spans(tk: Any, tokens: Any, masks: Any) -> Any:
    """(B, Lt) bool instruction-token mask (kvmask/ko_hooks._text_spans: pi0 '{instr}\\n', 'Task: ..., State: ...;',
    'Task: ...;')."""
    import torch

    ins = torch.zeros(tokens.shape, dtype=torch.bool)
    for i in range(tokens.shape[0]):
        ids = tokens[i][masks[i].bool()].tolist()
        text = tk.decode(ids[1:])
        if not text.startswith("Task: "):
            assert text.endswith("\n"), text
            s_i, e_i = 0, len(text) - 1
        elif ", State: " in text:
            s_i, e_i = len("Task: "), text.index(", State: ")
        else:
            s_i, e_i = len("Task: "), text.index(";")
        offs = tk(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        assert len(offs) == len(ids) - 1
        for j, (a, b) in enumerate(offs):
            if b > s_i and a < e_i and text[max(a, s_i): min(b, e_i)].strip():
                ins[i, 1 + j] = True
    return ins


def episode_list(args: argparse.Namespace) -> list[dict]:
    eps: list[dict] = []
    srcs = args.src.split(",")
    if "pro" in srcs:
        fr = Path(args.frames)
        for r in map(json.loads, (fr / "episodes.jsonl").read_text().splitlines()):
            g = r["first_grasp_object"]
            label = ("succ" if r["success"] else "fail_none" if g is None else
                     "fail_target" if g == r["target"] else "fail_other")
            eps.append(dict(src="pro", task=r["task_id"], level=r["level"], init=r["init_idx"],
                            instr=r["instruction"], label=label, grasp_obj=g, grasp_t=r["first_grasp_t"],
                            target=r["target"], wire=str(fr / r["frames"]), n_steps=r["n_steps"]))
    if "clean" in srcs:
        root = Path(args.clean_root)
        for a in range(10):
            bd = root / "baseline" / f"os{a}"
            for r in map(json.loads, (bd / "episodes.jsonl").read_text().splitlines()):
                if r["init_idx"] >= args.clean_inits:
                    continue
                g = r.get("first_grasp_object")
                eps.append(dict(src="clean", task=a, level="clean", init=r["init_idx"], instr=r["instruction"],
                                label="succ" if r["success_orig"] else "fail", grasp_obj=g,
                                grasp_t=r.get("first_grasp_t"), target=None, t_goal=r.get("t_new"),
                                wire=str(bd / "wire" / "libero_object" / f"task{a:02d}" /
                                         f"custom_os{a}_init{r['init_idx']:02d}.npz")))
    eps.sort(key=lambda e: (e["src"], e["task"], e["level"], e["init"]))
    k, n = map(int, args.shard.split("/"))
    return eps[k::n]


def run(args: argparse.Namespace) -> None:
    out = Path(args.out)
    (out / "eps").mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    import transformers.models.gemma.modeling_gemma as mg
    from transformers.cache_utils import DynamicCache

    from collect import gpu_lock
    from common import load_policy, load_tokenizer
    from lerobot.policies.common.vla_utils import OPENPI_ATTENTION_MASK_VALUE
    from lerobot.utils.constants import ACTION
    from phase11_listen import listen_tools

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    eps = episode_list(args)
    if args.limit_eps:
        eps = eps[: args.limit_eps]
    tk = load_tokenizer()

    orig_eager = mg.eager_attention_forward
    st: dict[str, Any] = {"on": False, "i": 0, "cols": {}, "rec": False, "grad": False}

    def eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):  # noqa: ANN001, ANN202
        if not st["on"]:
            return orig_eager(module, query, key, value, attention_mask, scaling, dropout, **kw)
        L = st["i"] % N_LAYERS
        st["i"] += 1
        P = st["P"]
        ks = mg.repeat_kv(key, module.num_key_value_groups)
        vs = mg.repeat_kv(value, module.num_key_value_groups)
        w = torch.matmul(query, ks.transpose(2, 3)) * scaling
        am = attention_mask
        cols = st["cols"].get(L)
        if cols is not None:
            am = am.clone()
            am[..., :P] = torch.where(cols[:, None, None, :],
                                      torch.as_tensor(OPENPI_ATTENTION_MASK_VALUE, dtype=am.dtype, device=am.device),
                                      am[..., :P])
        w = torch.nn.functional.softmax(w + am, dim=-1, dtype=torch.float32)
        o = torch.matmul(w.to(query.dtype), vs)  # (n, H, q, d)
        if st["rec"]:  # row 0 of this pass: estimators + exact per-region change of the attention output
            with torch.no_grad():
                regm = st["regm"]  # (R, P) float
                w0 = w[0, :, :, :P]  # (H, q, P)
                v0 = vs[0, :, :P].float()  # (H, P, d)
                o0 = o[0].float()  # (H, q, d)
                vn = value[0, 0, :P].float().norm(dim=-1)  # (P,)
                mR = torch.einsum("hqp,rp->hqr", w0, regm)  # (H, q, R)
                cR = torch.einsum("hqp,rp,hpd->hqrd", w0, regm, v0)  # (H, q, R, d)
                mass = mR.mean((0, 1))
                vnm = (regm @ vn) / regm.sum(-1).clamp(min=1)
                read = cR.norm(dim=-1).mean((0, 1))
                nh, nq, nr, dd = cR.shape
                oc = module.o_proj(cR.permute(2, 1, 0, 3).reshape(nr, nq, nh * dd).to(query.dtype))
                st["E"][L] = torch.stack([mass, vnm, mass * vnm, read, oc.float().norm(dim=-1).mean(-1)], -1)
                st["delta"][L] = (o0[:, :, None] - cR) / (1 - mR[..., None]).clamp(min=1e-6) - o0[:, :, None]
                if st["feat"] is not None:
                    wr = regm * w0.mean((0, 1))[None]  # (R, P)
                    st["feat"][L] = wr @ value[0, 0, :P].float() / wr.sum(-1, keepdim=True).clamp(min=1e-12)
        if st["grad"]:
            o.retain_grad()
            st["outs"][L] = o
        return o.transpose(1, 2).contiguous(), w

    mg.eager_attention_forward = eager

    with ExitStack() as stack:
        if not args.no_lock:  # --no-lock: the launcher holds the GPU lock for its shards
            gpu_lock(stack, [args.gpu], allow_any=True)
        policy, pre, post, _ep, env_post, *_ = load_policy("pi05", args.checkpoint, "libero_object", 10, "cuda")
        for prm in policy.parameters():
            prm.requires_grad_(False)
        model = policy.model
        prefix, sample, _ = listen_tools(policy)
        H, D = model.config.chunk_size, model.config.max_action_dim
        N = model.config.num_inference_steps
        cells = [(L, ri) for L in range(N_LAYERS) for ri in range(len(REGIONS))]
        nc = len(cells)

        def unnorm(a: Any) -> np.ndarray:  # (n, H, D) normalised → (n, H, 7) env actions
            steps = [env_post({ACTION: post(a[:, k])})[ACTION] for k in range(a.shape[1])]
            return torch.stack([s.float().cpu() for s in steps], 1).numpy()

        def batch_for(img: np.ndarray, img2: np.ndarray, state: np.ndarray, instr: str) -> dict:
            t = lambda x: torch.from_numpy(x).permute(2, 0, 1).float().div(255)[None]  # noqa: E731
            return pre({"observation.images.image": t(img), "observation.images.image2": t(img2),
                        "observation.state": torch.from_numpy(state).float()[None], "task": [instr]})

        def cache_n(layers: list, n: int, req: bool = False) -> tuple[Any, list]:
            lay = []
            leaves = []
            for k, v, sw in layers:
                vv = v.expand(n, -1, -1, -1)
                if req:
                    vv = vv.clone().requires_grad_(True)
                    leaves.append(vv)
                lay.append((k.expand(n, -1, -1, -1), vv, sw))
            return DynamicCache(tuple(lay)), leaves

        def denoise(pad: Any, layers: list, x: Any, t: float, cols: dict | None = None, req: bool = False) -> Any:
            n = x.shape[0]
            cache, leaves = cache_n(layers, n, req)
            st["cols"] = cols or {}
            st["on"], st["i"] = True, 0
            try:
                v = model.denoise_step(prefix_pad_masks=pad.expand(n, -1), past_key_values=cache, x_t=x,
                                       timestep=torch.full((n,), t, device=x.device, dtype=torch.float32))
            finally:
                st["on"], st["cols"] = False, {}
            return (v, leaves) if req else v

        def cell_cols(n_rows: int, P: int, rows: list[tuple[int, list]]) -> dict:
            """rows: (row index, [(L, region index), ...]) → {L: (n_rows, P) bool}."""
            out: dict[int, Any] = {}
            for r, cl in rows:
                for L, ri in cl:
                    if L not in out:
                        out[L] = torch.zeros(n_rows, P, dtype=torch.bool, device="cuda")
                    out[L][r] |= st["reg"][REGIONS[ri]]
            return out

        done = {p.stem for p in (out / "eps").glob("*.npz")}
        t_all = time.time()
        for ei, e in enumerate(eps):
            tag = f"{e['src']}_task{e['task']:02d}_{e['level']}_init{e['init']:02d}"
            if tag in done:
                continue
            d = np.load(e["wire"])
            ts = d["t"].tolist()
            if e["src"] == "clean":
                t_end = e.get("t_goal") or 10**9
                calls = [c for c, t in enumerate(ts) if t % CALL_EVERY == 0 and t < t_end]
            else:
                calls = list(range(len(ts)))
            if args.limit_calls:
                calls = calls[: args.limit_calls]
            R: dict[str, list] = {k: [] for k in ("est", "gt_step", "gt_s59", "gt_all", "th_sel", "dv_th",
                                                  "a_base", "a_guided", "a_base_n", "share", "feat_av",
                                                  "v_pool", "v_instr", "n_instr", "t", "check")}
            t0 = time.time()
            for c in calls:
                t_env = int(ts[c])
                st["feat"] = None
                with torch.no_grad():
                    ob = batch_for(d["image"][c], d["image2"][c], d["state"][c], e["instr"])
                    pad, layers, tokens, masks = prefix(ob)
                    P, lt = pad.shape[1], tokens.shape[1]
                    off = P - lt
                    padb = pad[0].bool()
                    ins = torch.zeros(P, dtype=torch.bool, device="cuda")
                    ins[off:] = text_spans(tk, tokens.cpu(), masks.cpu())[0].cuda()
                    txt = torch.zeros(P, dtype=torch.bool, device="cuda")
                    txt[off:] = masks[0].bool()
                    reg = {"cam1": torch.zeros(P, dtype=torch.bool, device="cuda"), "instr": ins & padb,
                           "textrest": txt & ~ins & padb}
                    reg["cam1"][:N_IMG] = True
                    reg["cam2"] = torch.zeros_like(reg["cam1"])
                    reg["cam2"][N_IMG:2 * N_IMG] = True
                    reg["cam1"] &= padb
                    reg["cam2"] &= padb
                    st["reg"], st["P"] = reg, P
                    st["regm"] = torch.stack([reg[nm].float() for nm in REGIONS])
                    single = cell_cols(nc + 2, P, [(1 + i, [cl]) for i, cl in enumerate(cells)])
                    for L in range(N_LAYERS):
                        single.setdefault(L, torch.zeros(nc + 2, P, dtype=torch.bool, device="cuda"))
                    noise = torch.randn(1, H, D, generator=torch.Generator().manual_seed(
                        seed_of(tag, c))).cuda()
                    probes = torch.randn(N_PROBE, H, DIMS, generator=torch.Generator().manual_seed(
                        seed_of(tag, c, "probe"))).cuda()
                    # features (b): pooled camera values, instruction values
                    vp, vi = [], []
                    idx_ins = torch.nonzero(reg["instr"]).flatten()[:16]
                    for k_, v_, _ in layers:
                        img = v_[0, 0, :2 * N_IMG].float().view(2, 16, 16, -1)
                        pooled = img.view(2, 8, 2, 8, 2, -1).mean((2, 4)).reshape(2, 64, -1)
                        vp.append(pooled.half().cpu())
                        z = torch.zeros(16, v_.shape[-1])
                        z[: len(idx_ins)] = v_[0, 0, idx_ins].float().cpu()
                        vi.append(z.half())
                    R["v_pool"].append(torch.stack(vp).numpy())
                    R["v_instr"].append(torch.stack(vi).numpy())
                    R["n_instr"].append(len(idx_ins))
                est = np.zeros((N, N_LAYERS, len(REGIONS), len(EST)), np.float32)
                gt_step = np.zeros((N, N_LAYERS, len(REGIONS)), np.float32)
                th_sel = np.zeros((N, N_LAYERS, len(REGIONS)), bool)
                share_k = np.zeros((N, N_LAYERS, len(REGIONS)), np.float32)
                dv_th = np.zeros((N, H, DIMS), np.float16)
                feat_av = np.zeros((len(FEAT_STEPS), N_LAYERS, len(REGIONS), layers[0][1].shape[-1]), np.float16)
                x = noise.clone()
                xs = []
                for k in range(N):
                    t = 1.0 - k / N
                    xs.append(x)
                    # 1. estimators: unmasked pass with N_PROBE rows (row 0 records), grads by Hutchinson probes
                    st["E"] = torch.zeros(N_LAYERS, len(REGIONS), 5, device="cuda")
                    st["delta"] = {}
                    st["feat"] = torch.zeros(N_LAYERS, len(REGIONS), layers[0][1].shape[-1], device="cuda") \
                        if k in FEAT_STEPS else None
                    st["outs"] = {}
                    st["rec"], st["grad"] = True, True
                    with torch.enable_grad():
                        v, leaves = denoise(pad, layers, x.expand(N_PROBE, -1, -1).contiguous(), t, req=True)
                        f = (v[:, :, :DIMS] * probes).sum()
                        f.backward()
                    st["rec"], st["grad"] = False, False
                    if st["feat"] is not None:
                        feat_av[FEAT_STEPS.index(k)] = st["feat"].half().cpu().numpy()
                    with torch.no_grad():
                        regm = st["regm"]
                        atp, gxa = [], []
                        for L in range(N_LAYERS):
                            g = st["outs"][L].grad.float()  # (N_PROBE, H, q, d)
                            atp.append(torch.einsum("nhqd,hqrd->nr", g, st["delta"][L]).pow(2).mean(0).sqrt())
                            gva = (leaves[L].grad.float()[:, 0, :P] * layers[L][1][0, 0, :P].float()[None]).sum(-1)
                            gxa.append((gva @ regm.T).pow(2).mean(0).sqrt())
                        est[k, :, :, 5] = torch.stack(atp).cpu().numpy()
                        est[k, :, :, 6] = torch.stack(gxa).cpu().numpy()
                        st["E"] = st["E"].cpu().numpy()
                        est[k, :, :, :5] = st["E"]
                        E = st["E"][:, :, 2]
                        sh = E / max(E.sum(), 1e-12)
                        share_k[k] = sh
                        sel = sh >= THRESH
                        th_sel[k] = sel
                        del st["outs"], st["delta"], leaves, v
                        # 2. ground truth at this step: row 0 control, rows 1..72 one cell each, row 73 th05 set
                        nr = nc + 2
                        cc = {L: m.clone() for L, m in single.items()}
                        for L in range(N_LAYERS):
                            cc[L][nc + 1] = (st["regm"][torch.from_numpy(sel[L]).cuda()].sum(0) > 0)
                        vk = denoise(pad, layers, x.expand(nr, -1, -1).contiguous(), t, cc)
                        dvm = (vk[:, :, :DIMS] - vk[:1, :, :DIMS]).float()
                        gt_step[k] = dvm[1: nc + 1].flatten(1).norm(dim=1).view(N_LAYERS, len(REGIONS)).cpu().numpy()
                        dv_th[k] = (-dvm[nc + 1]).cpu().numpy().astype(np.float16)  # v − v_masked
                        x = x - vk[:1] / N
                a_base = x.clone()
                # 3. trajectory knockouts: steps 5–9 (from the base x at step 5) and all steps
                for name, k0 in (("gt_s59", 5), ("gt_all", 0)):
                    nr = nc + 1
                    cc = {L: m[:nr] for L, m in single.items()}
                    xx = xs[k0].expand(nr, -1, -1).contiguous()
                    for k in range(k0, N):
                        xx = xx - denoise(pad, layers, xx, 1.0 - k / N, cc) / N
                    da = (xx[1:, :, :DIMS] - xx[:1, :, :DIMS]).float()
                    R[name].append(np.stack([da.flatten(1).norm(dim=1).view(N_LAYERS, len(REGIONS)).cpu().numpy(),
                                             da[:, :10].flatten(1).norm(dim=1).view(N_LAYERS, len(REGIONS))
                                             .cpu().numpy()], -1))
                    if name == "gt_all":
                        ctrl = float((xx[:1] - a_base).abs().max())
                # 4. th05_p2 guided trajectory (1 row)
                xg = noise.clone()
                for k in range(N):
                    t = 1.0 - k / N
                    if k not in GUIDE_STEPS:
                        xg = xg - denoise(pad, layers, xg, t) / N
                        continue
                    st["E"], st["delta"], st["feat"] = torch.zeros(N_LAYERS, len(REGIONS), 5, device="cuda"), {}, None
                    st["rec"] = True
                    vg = denoise(pad, layers, xg, t)
                    st["rec"] = False
                    E = st["E"][:, :, 2].cpu().numpy()
                    sel = E / max(E.sum(), 1e-12) >= THRESH
                    vm = denoise(pad, layers, xg, t, cell_cols(1, P, [(0, [(L, ri) for L in range(N_LAYERS)
                                                                         for ri in range(len(REGIONS))
                                                                         if sel[L, ri]])]))
                    vg = vg.clone()
                    vg[..., :DIMS] += W_GUIDE * (vg[..., :DIMS] - vm[..., :DIMS])
                    xg = xg - vg / N
                st["delta"] = {}
                if c == calls[0]:
                    ref = sample(pad, layers, noise)
                    chk = float((ref[0] - a_base[0, :, :7].float()).abs().max() / ref.abs().max())
                else:
                    chk = float("nan")
                R["check"].append([chk, ctrl])
                R["est"].append(est)
                R["gt_step"].append(gt_step)
                R["th_sel"].append(th_sel)
                R["share"].append(share_k)
                R["dv_th"].append(dv_th)
                R["feat_av"].append(feat_av)
                R["a_base_n"].append(a_base[0].float().cpu().numpy())
                R["a_base"].append(unnorm(a_base)[0])
                R["a_guided"].append(unnorm(xg)[0])
                R["t"].append(t_env)
            arrs = {k: np.asarray(v) for k, v in R.items()}
            meta = {k: (v if v is not None else "") for k, v in e.items()}
            np.savez(out / "eps" / f"{tag}.npz", meta=json.dumps(meta), calls=np.asarray(calls), **arrs)
            el = time.time() - t0
            log(f"[{ei + 1}/{len(eps)}] {tag} {len(calls)} calls {el:.0f}s ({el / max(len(calls), 1):.1f}s/call) "
                f"check {arrs['check'][0].round(5).tolist()} total {(time.time() - t_all) / 60:.1f} min")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--frames", default="/outputs/VLA-MI/circuit_tracing/phase40_influence/frames_pos_object")
    ap.add_argument("--clean-root", default="/outputs/VLA-MI/circuit_tracing/phase30")
    ap.add_argument("--clean-inits", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=5)
    ap.add_argument("--checkpoint", default="openpi:pi05_libero")
    ap.add_argument("--src", default="pro,clean")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--limit-eps", type=int, default=0)
    ap.add_argument("--limit-calls", type=int, default=0)
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
