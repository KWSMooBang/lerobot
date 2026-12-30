"""L16-17 text-read split, offline part (no rollouts): per-head attribution (S3a) and text K/V collection (3a).

Frames = the wire observations the policy was queried with in the kocam1_txtL16_17 frame-dump runs (engine
SC_OBS_DUMP: <dir>/<seed>.npz, t = 0 ... the first-close query). Per episode: t = 0 and the last `--pre` queries up to and
including the one whose chunk issued the first close.
  CUDA_VISIBLE_DEVICES=5 .venv/bin/python l1617_collect.py --frames <frames dir> --out <out dir> [--what attr,kv]
attr: for every (layer in 16, 17; query head h) the action chunk with the text read open only for that head at that
layer (cam2 read on every layer), plus ko_wall and kocam1_txtL16_17, same fixed noise per frame;
r = <a_h - a_wall, a_full - a_wall> / |a_full - a_wall|^2 (first 7 action dims, every chunk row).
Writes attr_frames.csv (per frame and pair: dot, |a_full - a_wall|^2, r) and attr_table.csv (pooled per task / group).
kv: under kocam1_txtL16_17, the prefix K / V on the text columns at L16 / L17 for the normal pass, the pass with every
row blocked from the target-name columns (noname) and the one blocked from the relation-phrase columns (norel), the
token ids / positions / region flags, and the expert's per-head attention on the text columns at L16 / L17 (first
denoising step and the 10-step mean, per action row). One npz per task: kv_<block>_t<task>.npz.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.argv, _argv = [sys.argv[0]], sys.argv  # smoke_pi parses its own argv at import
import smoke_pi  # noqa: E402,F401
from smoke_pi import guide_hooks as gh, load_any  # noqa: E402

sys.argv = _argv
from lerobot.utils.constants import OBS_STATE  # noqa: E402

BLOCK = {"base_set": {0: "PP-O", 6: "PP-O", 7: "PP-O", 8: "PP-O", 9: "PP-O", 1: "PP-S", 4: "PP-S"},
         "extra_set": {8: "PT-S", 9: "CF-S", 12: "CF-S"}}
REL_TASKS = {("PP-S", 1), ("PT-S", 8), ("CF-S", 9), ("CF-S", 12)}  # r_rel; PP-S t4 reported on its own
ALL = list(range(18))
CAM2 = {"region": "cam2", "layers": ALL}


def frames(root: Path, pre: int) -> list[dict]:
    out = []
    for sub, bmap in BLOCK.items():
        for f in sorted((root / sub).glob("*.npz")):
            z = np.load(f)
            seed = int(z["seed"])
            task, init = (seed // 100) % 100, seed % 100
            if task not in bmap:
                continue
            q = list(z["query"])
            fcq = int(z["first_close_q"])
            pick = {0} | ({x for x in q if x <= fcq and x > fcq - pre} if fcq >= 0 else set(q[-pre:]))
            for j, qq in enumerate(q):
                if qq in pick:
                    out.append({"block": bmap[task], "task": task, "init": init, "t": int(z["t"][j]), "q": int(qq),
                                "first_close_q": fcq, "instruction": str(z["instruction"]), "image": z["image"][j],
                                "image2": z["image2"][j], "state": z["state"][j], "seed": seed})
    return out


def write_tables(rows: list[dict], out: Path) -> None:
    grp: dict = defaultdict(lambda: [0.0, 0.0, []])
    for r in rows:
        keys = [f"{r['block']}_t{r['task']}"]
        if r["block"] == "PP-O":
            keys.append("ppo")
        if (r["block"], r["task"]) in REL_TASKS:
            keys.append("rel")
        for k in keys:
            g = grp[(k, r["layer"], r["head"])]
            g[0] += r["dot"]
            g[1] += r["den"]
            if r["den"] > 1e-6:
                g[2].append(r["r"])
    tab = []
    for (k, Ly, hh), (sd, sn, rl) in sorted(grp.items()):
        tab.append({"group": k, "layer": Ly, "head": hh, "r_pooled": sd / sn if sn > 0 else float("nan"),
                    "r_median": float(np.median(rl)) if rl else float("nan"), "n_frames": len(rl)})
    with open(out / "attr_table.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tab[0]))
        w.writeheader()
        w.writerows(tab)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--what", default="attr,kv")
    ap.add_argument("--pre", type=int, default=3, help="queries up to and including the first-close query")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--screen", default="", help="what=screen: comma list of configs, r against base_cfg")
    ap.add_argument("--base_cfg", default="kocam1_txtL16")
    ap.add_argument("--limit", type=int, default=0, help="first n frames only (smoke)")
    ap.add_argument("--shard", default="0/1", help="i/n: attr runs on frames[i::n], writes attr_frames_s<i>.csv")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.what == "merge":
        rows = []
        for f in sorted(out.glob("attr_frames_s*.csv")):
            with open(f) as fh:
                for r in csv.DictReader(fh):
                    rows.append({k: (v if k == "block" else float(v) if k in ("dot", "den", "r") else int(v))
                                 for k, v in r.items()})
        print(len(rows), "rows merged", flush=True)
        write_tables(rows, out)
        return
    si, sn = (int(x) for x in a.shard.split("/"))
    fr = frames(Path(a.frames), a.pre)
    if a.limit:
        fr = fr[: a.limit]
    print(len(fr), "frames", flush=True)
    L = load_any("openpi:pi05_libero", None, "libero_object", 5, "cuda")
    pol, pre = L.policy, L.pre
    C = json.load(open(HERE / "configs.json"))
    nh = 8

    def batch(rs: list[dict]) -> dict:
        t = lambda k: torch.from_numpy(np.stack([r[k] for r in rs])).permute(0, 3, 1, 2).float() / 255  # noqa: E731
        return pre({"observation.images.image": t("image"), "observation.images.image2": t("image2"),
                    OBS_STATE: torch.from_numpy(np.stack([r["state"] for r in rs])).float(),
                    "task": [r["instruction"] for r in rs]})

    def noise_for(rs: list[dict]) -> torch.Tensor:
        gs = []
        for r in rs:
            g = torch.Generator().manual_seed(r["seed"] * 1000 + r["q"])
            gs.append(torch.randn((pol.config.chunk_size, pol.config.max_action_dim), generator=g))
        return torch.stack(gs).cuda()

    def run(spec: dict, b: dict, nz: torch.Tensor) -> tuple:
        h = gh.attach_guide(pol, spec)
        with torch.inference_mode():
            pol.reset()
            o = pol.predict_action_chunk(b, noise=nz).float().cpu()
        st = dict(h["stats"])
        pol._guide_detach()
        return o, st

    if a.what == "screen":
        names = a.screen.split(",")
        rows = []
        fa = fr[si::sn]
        for i in range(0, len(fa), a.bs):
            rs = fa[i:i + a.bs]
            b, nz = batch(rs), noise_for(rs)
            aw, _ = run(C["ko_wall"], b, nz)
            ab, _ = run(C[a.base_cfg], b, nz)
            df = (ab - aw)[..., :7].flatten(1)
            den = (df * df).sum(-1)
            for nm in names:
                at, st = run(C[nm], b, nz)
                dot = ((at - aw)[..., :7].flatten(1) * df).sum(-1)
                mx = float((at - ab).abs().max())
                for j, r in enumerate(rs):
                    rows.append({"block": r["block"], "task": r["task"], "init": r["init"], "t": r["t"],
                                 "fc": int(r["q"] == r["first_close_q"]), "cfg": nm, "dot": float(dot[j]),
                                 "den": float(den[j]), "r": float(dot[j] / den[j]) if den[j] > 0 else float("nan"),
                                 "maxdiff_base": mx,
                                 "dv": st.get("vproj_dv_L16", 0.0) / max(st.get("vproj_builds", 1), 1),
                                 "vnorm": st.get("vproj_v_L16", 0.0) / max(st.get("vproj_builds", 1), 1)})
            print(f"screen {i + len(rs)}/{len(fa)}", flush=True)
        with open(out / f"screen_frames_s{si}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        return

    if "attr" in a.what:
        pairs = [(Ly, hh) for Ly in (16, 17) for hh in range(nh)]
        rows = []
        fa = fr[si::sn]
        for i in range(0, len(fa), a.bs):
            rs = fa[i:i + a.bs]
            b, nz = batch(rs), noise_for(rs)
            aw, _ = run(C["ko_wall"], b, nz)
            af, _ = run(C["kocam1_txtL16_17"], b, nz)
            df = (af - aw)[..., :7].flatten(1)
            den = (df * df).sum(-1)
            for Ly, hh in pairs:
                spec = {"keep_only": [CAM2, {"region": "text", "layers": [Ly]}],
                        "head_mask": [{"layers": [Ly], "region": "text", "heads": [hh]}]}
                ah, st = run(spec, b, nz)
                dot = ((ah - aw)[..., :7].flatten(1) * df).sum(-1)
                for j, r in enumerate(rs):
                    rows.append({"block": r["block"], "task": r["task"], "init": r["init"], "t": r["t"],
                                 "fc": int(r["q"] == r["first_close_q"]), "layer": Ly, "head": hh,
                                 "dot": float(dot[j]), "den": float(den[j]),
                                 "r": float(dot[j] / den[j]) if den[j] > 0 else float("nan")})
            print(f"attr {i + len(rs)}/{len(fa)}", flush=True)
        with open(out / ("attr_frames.csv" if sn == 1 else f"attr_frames_s{si}.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        if sn == 1:
            write_tables(rows, out)

    if "kv" in a.what:
        tkz = __import__("common").load_tokenizer()
        by_task: dict = defaultdict(list)
        for r in fr:
            by_task[(r["block"], r["task"])].append(r)
        for (blk, task), rs_all in sorted(by_task.items()):
            rec: dict = defaultdict(list)
            for i in range(0, len(rs_all), a.bs):
                rs = rs_all[i:i + a.bs]
                b, nz = batch(rs), noise_for(rs)
                gh.ATTN_REC = {"layers": [16, 17], "out": []}
                gh.PREFIX_PROBE = {"prefixes": {"noname": [{"rows": "all", "cols": "target"}],
                                                "norel": [{"rows": "all", "cols": "rel"}]},
                                   "layers": [16, 17], "out": {}}
                spec = dict(C["kocam1_txtL16_17"])
                spec["attn_log"] = True
                run(spec, b, nz)
                stt = gh._ZERO_STATE["st"]
                reg = {k: stt["reg"][k].cpu() for k in ("text", "instr", "bos", "state", "target", "rel")}
                P = stt["P"]
                toks = b["observation.language.tokens"].cpu()
                off = P - toks.shape[1]
                kv = gh.PREFIX_PROBE["out"]
                att = gh.ATTN_REC["out"]
                for j, r in enumerate(rs):
                    idx = reg["text"][j].nonzero()[:, 0]
                    rec["pos"].append(idx.numpy())
                    rec["token_id"].append(toks[j, idx - off].numpy())
                    rec["token_str"].append(np.array([tkz.decode([int(x)]) for x in toks[j, idx - off]]))
                    for k in ("instr", "bos", "state", "target", "rel"):
                        rec["is_" + k].append(reg[k][j, idx].numpy())
                    for nm in ("normal", "noname", "norel"):
                        rec[f"K_{nm}"].append(kv[nm][0][j][:, 0][:, idx].numpy().astype(np.float32))  # (2, n, D)
                        rec[f"V_{nm}"].append(kv[nm][1][j][:, 0][:, idx].numpy().astype(np.float32))
                    for Ly in (16, 17):
                        ps = [e["probs"][j] for e in att if e["L"] == Ly]  # per step (H, rows, n_text)
                        rec[f"attn_L{Ly}_step0"].append(ps[0].numpy().astype(np.float16))
                        rec[f"attn_L{Ly}_mean"].append(torch.stack(ps).mean(0).numpy().astype(np.float16))
                    for k in ("init", "t", "q", "first_close_q", "seed"):
                        rec[k].append(r[k])
                gh.ATTN_REC = gh.PREFIX_PROBE = None
            n = max(len(p) for p in rec["pos"])
            pad = {}
            for k, v in rec.items():
                if isinstance(v[0], np.ndarray) and v[0].ndim >= 1 and k not in ("init", "t", "q", "first_close_q",
                                                                                 "seed"):
                    if k.startswith(("K_", "V_")):
                        arr = np.zeros((len(v), v[0].shape[0], n, v[0].shape[2]), np.float32)
                        for i_, x in enumerate(v):
                            arr[i_, :, : x.shape[1]] = x
                    elif k.startswith("attn_"):
                        arr = np.zeros((len(v), *v[0].shape[:-1], n), np.float16)
                        for i_, x in enumerate(v):
                            arr[i_, ..., : x.shape[-1]] = x
                    else:
                        fill = "" if v[0].dtype.kind == "U" else 0
                        arr = np.full((len(v), n), fill, dtype=v[0].dtype if v[0].dtype.kind != "U" else "<U16")
                        for i_, x in enumerate(v):
                            arr[i_, : len(x)] = x
                    pad[k] = arr
                else:
                    pad[k] = np.array(v)
            pad["n_text"] = np.array([len(p) for p in rec["pos"]])
            pad["instruction"] = np.array(rs_all[0]["instruction"])
            pad["layers"] = np.array([16, 17])
            np.savez_compressed(out / f"kv_{blk}_t{task:02d}.npz", **pad)
            print("kv", blk, task, len(rs_all), "frames", flush=True)


if __name__ == "__main__":
    main()
