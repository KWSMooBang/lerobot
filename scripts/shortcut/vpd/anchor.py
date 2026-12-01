"""T040 anchor check: does VPD (config A) recover T038's expert L16 H3 instruction head? Protocol: PREREG addendum B.

    scripts/shortcut/vpd/run_gpu.sh anchor .venv312/bin/python scripts/shortcut/vpd/anchor.py \
        --run /data0/.../vpd/stage2/main/imp<c> --out /outputs/VLA-shortcut-exps/vpd/stage2/anchor

Per observation (all eval stores): head-wise attention shares of L16 on each key segment (target mode), CI of
every L16 q-subcomponent (mean over the 50 action positions). Then tracking (Spearman), static score (head-3
query direction of each subcomponent against the instruction keys, RoPE folded into the keys:
RoPE(q)·k = q·(k⊙cos − rotate_half(k⊙sin))), ablation (candidates' masks → 0) vs random sets, verdict.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import pi05_vpd as pv  # noqa: E402
import train as tr  # noqa: E402
import train_store as ts  # noqa: E402
import vpd_store as vs  # noqa: E402
from transformers.models.gemma.modeling_gemma import rotate_half  # noqa: E402

L, HEAD, TASK = 16, 3, 3  # layer, head, segment id "task" (instruction words)
QN = f"ae.{L:02d}.q"


def shares(w: torch.Tensor, seg: torch.Tensor) -> torch.Tensor:
    """w [B, H, 50, P + 50] → [B, H, 8] share of each segment (0–5 prefix, 6 = action keys, 7 = padding)."""
    B, H, Q, K = w.shape
    P = seg.shape[1]
    full = torch.cat([seg, torch.full((B, K - P), 6, dtype=seg.dtype, device=seg.device)], 1)
    wq = w.float().mean(2)  # mean over the 50 action queries
    return torch.zeros(B, H, 8, device=w.device).scatter_add_(2, full[:, None].expand(B, H, K), wq)


def forward_shares(stack, wrappers, cache, masks=None, deltas=None) -> torch.Tensor:
    att: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        pv.run_layers(stack, cache, wrappers, masks, deltas, attn=att)
    return shares(att[L], cache.seg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--stores", default=str(ts.STORES))
    ap.add_argument("--sets", default=",".join(ts.EVAL_SETS))
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--n-random", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    run = Path(a.run)
    ck = torch.load(run / "ckpt.pt", map_location="cpu")
    meta = ck["meta"]
    policy, _ = tr.load_policy(a.device)
    stack = pv.JointStack.from_pi05(policy.model, policy.config.output_features["action"].shape[0])
    layers = pv.parse_layers(pv.CONFIGS.get(meta["args"]["config"], meta["args"]["config"]))
    wrappers = pv.install(policy.model, pv.module_specs(layers), lambda sp, di, do: meta["C"][sp.name])
    with torch.no_grad():
        for n, w in wrappers.items():
            w.V.copy_(ck["V"][n])
            w.U.copy_(ck["U"][n])
    gd, mg = pv.ci_groups(wrappers)
    ci_fn = pv.PiCITransformer(gd, mg, meta["C"], pv.CIConfig(**meta["ci"])).to(dev)
    ci_fn.load_state_dict(ck["ci_fn"])
    scaling = stack.pg_layers[L].self_attn.scaling
    hd = 256

    # ---- pass 1: shares, CI, static key statistics
    per_set: dict[str, dict[str, Any]] = {}
    caches: list[tuple[str, dict]] = []
    CI_all, S_all, ACT_all, set_of = [], [], [], []
    abar_sum = torch.zeros(hd, device=dev)
    n_obs = 0
    for s in a.sets.split(","):
        st = vs.Store(Path(a.stores) / f"{meta['args']['config']}_{s}")
        n = min(len(st), a.n)
        for lo in range(0, n, a.chunk):
            hb = st.host_batch(np.arange(lo, min(n, lo + a.chunk)))
            c = st.to_cache(hb, dev)
            _, acts = pv.target_pass(stack, c, wrappers)
            with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                ci_lower, _, _ = ci_fn(acts, c.valid)
            sh = forward_shares(stack, wrappers, c)
            CI_all.append(ci_lower[QN].float().mean(1).cpu())
            ACT_all.append((acts[QN].float() @ wrappers[QN].V.detach().float()).mean(1).cpu())
            S_all.append(sh.cpu())
            set_of += [s] * c.batch
            # static: m = mean over queries of k⊙cos − rotate_half(k⊙sin); task-key mean minus other-valid-key mean
            k = c.kv[L][0][:, 0].float()  # B, P, hd
            cos, sin = stack.rotary_emb(torch.zeros(c.batch, 50, hd, device=dev, dtype=torch.float32), c.pos)
            m = torch.zeros_like(k)
            for qi in range(50):
                cq, sq = cos[:, qi, None, :], sin[:, qi, None, :]
                m += k * cq - rotate_half(k * sq)
            m /= 50
            seg = c.seg
            is_task = (seg == TASK).float()
            is_other = ((seg != TASK) & (seg < 6)).float()
            a_b = (m * is_task[..., None]).sum(1) / is_task.sum(1, keepdim=True).clamp_min(1) - (m * is_other[..., None]).sum(1) / is_other.sum(1, keepdim=True)
            abar_sum += a_b.sum(0)
            n_obs += c.batch
            caches.append((s, hb))
        print(f"[anchor] {s}: {n} obs", flush=True)
    CI = torch.cat(CI_all).numpy()  # N, C
    S = torch.cat(S_all).numpy()  # N, H, 8
    sets = np.array(set_of)
    y = S[:, HEAD, TASK]
    abar = abar_sum / n_obs
    U = wrappers[QN].U.detach().float()  # C, 2048
    u_h = U[:, HEAD * hd : (HEAD + 1) * hd]
    static = (scaling * (u_h @ abar)).cpu().numpy()  # per subcomponent: Δ logit (instruction − other keys) per unit activation
    # a subcomponent's query contribution is (x·V_c)·U_c, so its effect on the instruction-vs-other logit is
    # (x·V_c)·static_c: `eff` = static × mean activation (the verdict uses eff; |static| reported too)
    mean_act = torch.cat(ACT_all).numpy().mean(0)
    eff = static * mean_act
    alive = CI.mean(0) > 1e-3
    rho = np.full(CI.shape[1], np.nan)
    for c in np.flatnonzero(alive):
        if CI[:, c].std() > 0:
            rho[c] = spearmanr(CI[:, c], y).statistic
    order = [c for c in np.argsort(-np.nan_to_num(rho, nan=-2)) if alive[c]]
    cand = [int(c) for c in order[: a.k] if rho[c] >= 0.3]
    alive_idx = np.flatnonzero(alive)

    def pct(v: np.ndarray, x: float) -> float:
        return float((v <= x).mean() * 100)

    st_alive = static[alive_idx]
    abs_alive = np.abs(st_alive)
    eff_alive = eff[alive_idx]

    # ---- pass 2: ablation on all cached observations
    def ablate(sub: list[int]) -> np.ndarray:
        outs = []
        for s, hb in caches:
            st = vs.Store(Path(a.stores) / f"{meta['args']['config']}_{s}")
            c = st.to_cache(hb, dev)
            masks = {n: torch.ones(c.batch, 50, w.C, device=dev) for n, w in wrappers.items()}
            deltas = {n: torch.ones(c.batch, 50, device=dev) for n in wrappers}
            if sub:
                masks[QN][..., sub] = 0.0
            outs.append(forward_shares(stack, wrappers, c, masks, deltas).cpu().numpy())
        return np.concatenate(outs)

    base = ablate([])
    res: dict[str, Any] = {"n_obs": int(len(y)), "n_alive_q": int(alive.sum()), "C_q": int(CI.shape[1])}
    res["H3_task_share"] = {s: float(y[sets == s].mean()) for s in np.unique(sets)} | {"all": float(y.mean())}
    res["task_share_by_head"] = S[:, :, TASK].mean(0).tolist()
    res["top_rho"] = [{"c": int(c), "rho": float(rho[c]), "meanCI": float(CI[:, c].mean()), "static": float(static[c]),
                       "static_pct_alive": pct(st_alive, static[c]), "abs_static_pct_alive": pct(abs_alive, abs(static[c])),
                       "mean_act": float(mean_act[c]), "eff": float(eff[c]), "eff_pct_alive": pct(eff_alive, eff[c])} for c in order[:10]]
    res["candidates"] = cand
    res["rho_per_set_for_candidates"] = {s: [float(spearmanr(CI[sets == s, c], y[sets == s]).statistic) if CI[sets == s, c].std() > 0 else None
                                             for c in cand] for s in np.unique(sets)}
    if cand:
        abl = ablate(cand)
        d_h3 = abl[:, HEAD, TASK] - base[:, HEAD, TASK]
        other = [h for h in range(S.shape[1]) if h != HEAD]
        d_other = np.abs(abl[:, other, TASK] - base[:, other, TASK]).mean()
        rel_h3 = float(d_h3.mean() / base[:, HEAD, TASK].mean())
        rng = np.random.default_rng(0)
        rand = []
        for _ in range(a.n_random):
            sub = [int(x) for x in rng.choice(alive_idx, len(cand), replace=False)]
            ab = ablate(sub)
            rand.append(float((ab[:, HEAD, TASK] - base[:, HEAD, TASK]).mean() / base[:, HEAD, TASK].mean()))
        static_ok = all(pct(eff_alive, eff[c]) >= 90 for c in cand)
        res["ablation"] = {
            "H3_task_share_base": float(base[:, HEAD, TASK].mean()), "H3_task_share_ablated": float(abl[:, HEAD, TASK].mean()),
            "rel_change_H3": rel_h3, "other_heads_mean_abs_change": float(d_other),
            "other_heads_rel": float(d_other / max(abs(d_h3.mean()), 1e-12)),
            "random_rel_change_H3": rand, "random_mean_abs_rel": float(np.mean(np.abs(rand))),
            "per_set_rel_change_H3": {s: float(d_h3[sets == s].mean() / base[sets == s, HEAD, TASK].mean()) for s in np.unique(sets)},
        }
        ab_ok = rel_h3 <= -0.25 and d_other < abs(d_h3.mean()) / 3 and np.mean(np.abs(rand)) < abs(rel_h3) / 3
        res["checks"] = {"candidates": True, "eff_static_ge_p90": static_ok, "ablation": bool(ab_ok)}
        recovered = static_ok and ab_ok
    else:
        res["checks"] = {"candidates": False}
        recovered = False
    conv = None
    evp = run / "evals.jsonl"
    if evp.exists():
        ev = [json.loads(x) for x in evp.read_text().splitlines() if x.strip()]
        w1 = [e for e in ev if 40000 <= e["step"] < 45000]
        w2 = [e for e in ev if e["step"] >= 45000]
        if w1 and w2:
            f = lambda w, k: float(np.mean([e[k] for e in w]))  # noqa: E731
            conv = {k: {"40-45k": f(w1, k), "45-50k": f(w2, k), "rel": abs(f(w2, k) - f(w1, k)) / max(abs(f(w1, k)), 1e-12)}
                    for k in ("PGDRecon_20step", "l0/total_ae_per_pos")}
            conv["converged"] = all(v["rel"] < 0.10 for v in conv.values() if isinstance(v, dict))
    res["convergence"] = conv
    res["verdict"] = "recovered" if recovered else ("absent" if conv and conv.get("converged") else "unconverged")
    np.savez_compressed(out / "anchor_arrays.npz", CI=CI, shares=S, sets=sets, static=static, eff=eff, mean_act=mean_act, rho=rho, base=base)
    (out / "anchor.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps({k: res[k] for k in ("H3_task_share", "candidates", "checks", "verdict")}, default=float), flush=True)
    print(json.dumps(res.get("ablation", {}), default=float), flush=True)
    print(json.dumps(res["top_rho"][:5], default=float), flush=True)


if __name__ == "__main__":
    main()
