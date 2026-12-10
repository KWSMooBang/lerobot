"""Circuit tracing T076: composition sentences in LIBERO-Goal — at which step a novel sentence is followed or dropped.

Question (human, 2026-12-10): analyse graphs on LIBERO-Goal and the composition candidates (cand31) and find what
differs between candidates the policy composes (reaches the new goal) and those it does not.

Data: the cand31 / train10 rollouts (A100, 2026-11-12, same pi05lib checkpoint): the wire observation of every policy
call (experiments/libero_goal_composition/_raw/attn/obs), the event table (8_phase_traj/events/events_Goal.csv) and
the role table of T026 (9_composition_traits/roles.csv). Open-loop, deployed precision, one noise per frame shared by
every sentence, so every difference on a frame is the sentence's.

Two decision points:
  D1 object      call 0 of every candidate episode (nothing has moved). Sentences: the candidate C and the 10 trained
                 ones. ref = the candidate's base task (roles.csv, first), src = a trained task on C's object.
  D2 destination post-grasp frames that hold object X (grasp call + 1, + 2, + 4, before release):
                 "tr"  trained episodes of a task on X (A = that task) — every candidate whose object is X;
                 "own" the candidate's own episodes whose first grasp is X (A = C's object source).
                 ref = A, src = B = C's destination source (roles.csv; mean action if several).
Per (frame, sentence) the normalised 50 × 7 action chunk a is kept (actions.npz). Per (frame, candidate):
  nearest    trained sentence with the nearest action to a_C
  follow     ⟨a_C − a_ref, a_src − a_ref⟩ / ‖a_src − a_ref‖²   (1 = acts like src, 0 = like ref)
  rel        ‖a_C − a_ref‖ / ‖a_ref‖ ; rel_src = ‖a_src − a_ref‖ / ‖a_ref‖ (the trained contrast on the same frame)
  path_X     ref's VLM cache with C's keys/values in region X (img, txt, cam1, cam2, cam2_L12-14, img_L0-8, img_L9-17),
             share of a_C − a_ref it carries (proj, as T071)
  code_src   ref's cache with src's image keys/values, proj on the src axis (can the action expert do src's move on
             this frame when handed the trained sentence's image code) ; code_C = ref ⊕ C's image K/V on the same axis
  write_R    value change vs ref at image region R (cam1 / cam2 at VLM layers 12–14, img at 9–17):
             cos(v_C − v_ref, v_src − v_ref) and ‖v_C − v_ref‖ / ‖v_src − v_ref‖
Checks: the re-implemented sampler equals predict_action_chunk; a hybrid with every position from C equals C.

Usage: python phase16_compose.py --out <dir> --gpu 0 [--limit N] [--parts d1,d2tr,d2own]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SHORTCUT = HERE.parent
for p in (str(HERE), str(SHORTCUT), str(SHORTCUT / "sae"), str(SHORTCUT / "train")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COMP = Path("/outputs/VLA-shortcut-exps/experiments/libero_goal_composition")
OBS = COMP / "_raw/attn/obs"
TXT0 = 768
HYB: dict[str, tuple[Any, tuple[int, int]]] = {
    "img": (None, (0, TXT0)),
    "txt": (None, (TXT0, 10**6)),
    "cam1": (None, (0, 256)),
    "cam2": (None, (256, 512)),
    "cam2_L12-14": ([12, 13, 14], (256, 512)),
    "img_L0-8": (list(range(9)), (0, TXT0)),
    "img_L9-17": (list(range(9, 18)), (0, TXT0)),
}
WRITE = {"cam1_L12-14": ([12, 13, 14], (0, 256)), "cam2_L12-14": ([12, 13, 14], (256, 512)),
         "img_L9-17": (list(range(9, 18)), (0, 512))}
OBJ_NAME = {"bowl": "akita_black_bowl_1", "wine bottle": "wine_bottle_1", "cream cheese": "cream_cheese_1",
            "plate": "plate_1"}
TASK_OBJ = {2: "bowl", 3: "wine bottle", 4: "bowl", 5: "bowl", 7: "cream cheese", 9: "bowl", 10: "wine bottle"}


def sentence_object(s: str) -> str | None:
    """object the sentence moves first (put / push / pick up the X)."""
    m = re.search(r"(?:put|push|pick up) the (bowl|wine bottle|cream cheese|plate)", s)
    return m.group(1) if m else None


def tasks_of(cell: Any) -> list[int]:
    if pd.isna(cell) or str(cell) == "":
        return []
    return [int(float(x)) for x in str(cell).split(";")]


def first_int(cell: Any) -> int | None:
    t = tasks_of(cell)
    return t[0] if t else None


def load_tables() -> tuple[pd.DataFrame, pd.DataFrame, dict[int, str]]:
    ev = pd.read_csv(COMP / "8_phase_traj/events/events_Goal.csv")
    roles = pd.read_csv(COMP / "9_composition_traits/roles.csv").set_index("cand")
    goal = {}
    for t in range(10):
        z = np.load(OBS / "ours-goal-custom-train10" / f"ctl_t{t:02d}_train_i00.npz")
        goal[t + 1] = str(z["instruction"])
    return ev, roles, goal


def obs_file(group: str, task: str, init: int) -> Path:
    if group == "train":
        return OBS / "ours-goal-custom-train10" / f"ctl_t{int(task[1:]) - 1:02d}_train_i{init:02d}.npz"
    return OBS / "ours-goal-custom-cand31" / f"{task}_i{init:02d}.npz"


def build_frames(ev: pd.DataFrame, roles: pd.DataFrame, goal: dict[int, str], parts: list[str]) -> list[dict]:
    """one dict per frame: file, call, part, and the candidate sentences evaluated there with their ref / src."""
    cands = {c: str(r.instruction) for c, r in roles.iterrows()}
    cobj = {c: sentence_object(s) for c, s in cands.items()}
    frames: list[dict] = []
    fid = 0
    if "d1" in parts:
        for r in ev[ev.group == "cand"].itertuples():
            c = str(r.task)
            base = first_int(roles.loc[c, "base_task"])
            src_l = tasks_of(roles.loc[c, "object_source"]) or tasks_of(roles.loc[c, "A_tasks"])
            frames.append(dict(fid=fid, part="d1", file=str(obs_file("cand", c, int(r.init))), call=0, task=c,
                               init=int(r.init), judge=str(r.judge_cat),
                               cands=[dict(cand=c, ref=[base] if base else [], src=src_l)]))
            fid += 1
    if "d2tr" in parts:
        for r in ev[(ev.group == "train") & ev.grasp_call.notna()].itertuples():
            t = int(str(r.task)[1:])
            X = TASK_OBJ.get(t)
            if X is None:
                continue
            g0 = int(str(r.grasp_call).split(";")[0])
            rel0 = str(r.release_call).split(";")[0]
            rel0 = int(float(rel0)) if rel0 not in ("nan", "") else 10**6
            cl = [c for c, o in cobj.items() if o == X]
            for dc in (1, 2, 4):
                if g0 + dc >= rel0 or g0 + dc >= 30:
                    continue
                frames.append(dict(fid=fid, part="d2tr", file=str(obs_file("train", str(r.task), int(r.init))),
                                   call=g0 + dc, task=str(r.task), init=int(r.init), judge="train",
                                   cands=[dict(cand=c, ref=[t], src=tasks_of(roles.loc[c, "B_tasks"])) for c in cl]))
                fid += 1
    if "d2own" in parts:
        for r in ev[(ev.group == "cand") & ev.grasp_call.notna()].itertuples():
            c = str(r.task)
            X = cobj.get(c)
            if X is None or str(r.grasp_obj).split(";")[0] != OBJ_NAME[X]:
                continue
            A = tasks_of(roles.loc[c, "A_tasks"])
            A = [a for a in A if TASK_OBJ.get(a) == X] or [a for a, o in TASK_OBJ.items() if o == X][:1]
            g0 = int(str(r.grasp_call).split(";")[0])
            rel0 = str(r.release_call).split(";")[0]
            rel0 = int(float(rel0)) if rel0 not in ("nan", "") else 10**6
            for dc in (1, 2, 4):
                if g0 + dc >= rel0 or g0 + dc >= 30:
                    continue
                frames.append(dict(fid=fid, part="d2own", file=str(obs_file("cand", c, int(r.init))), call=g0 + dc,
                                   task=c, init=int(r.init), judge=str(r.judge_cat),
                                   cands=[dict(cand=c, ref=A, src=tasks_of(roles.loc[c, "B_tasks"]))]))
                fid += 1
    return frames


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--model", default="pi05lib")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--parts", default="d1,d2tr,d2own")
    ap.add_argument("--limit", type=int, default=0, help="smoke: only this many frames per part")
    ap.add_argument("--out-root", default=os.environ.get("SC_OUT_ROOT", "/outputs/VLA-shortcut-exps"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    from collect import gpu_lock, noise_for, resolve_model
    from common import load_policy
    from phase11_listen import listen_tools

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    t_start = time.time()
    ev, roles, goal = load_tables()
    cands = {c: str(r.instruction) for c, r in roles.iterrows()}
    parts = args.parts.split(",")
    frames = build_frames(ev, roles, goal, parts)
    if args.limit:
        keep, seen = [], {}
        for f in frames:
            seen[f["part"]] = seen.get(f["part"], 0) + 1
            if seen[f["part"]] <= args.limit:
                keep.append(f)
        frames = keep
    log(f"{len(frames)} frames: " + ", ".join(f"{p} {sum(f['part'] == p for f in frames)}" for p in parts))
    (out / "frames.json").write_text(json.dumps(frames))

    rows: list[dict] = []
    act_store: dict[str, np.ndarray] = {}
    checks: list[dict] = []
    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)  # GPU 0: explicit instruction
        m = resolve_model(args.model, Path(args.out_root))
        policy, pre, *_ = load_policy("pi05", m["ckpt"], "libero_spatial", 10, "cuda", m["adapter"])
        model = policy.model
        prefix, sample, _hybrid = listen_tools(policy)
        noise_shape = (model.config.chunk_size, model.config.max_action_dim)
        goal_ids = list(range(1, 11))

        def batch_for(d: Any, call: int, sents: list[str]) -> dict:
            n = len(sents)
            img = torch.from_numpy(d["image"][call]).permute(2, 0, 1).float().div(255)
            img2 = torch.from_numpy(d["image2"][call]).permute(2, 0, 1).float().div(255)
            st = torch.from_numpy(d["state"][call]).float()
            return pre({"observation.images.image": img[None].repeat(n, 1, 1, 1),
                        "observation.images.image2": img2[None].repeat(n, 1, 1, 1),
                        "observation.state": st[None].repeat(n, 1), "task": list(sents)})

        def run_prefix(d: Any, call: int, sents: list[str], chunk: int = 32) -> tuple[Any, list]:
            pads, lays = [], []
            for i in range(0, len(sents), chunk):
                P = prefix(batch_for(d, call, sents[i : i + chunk]))
                pads.append(P[0])
                lays.append(P[1])
            # text lengths are padded to the tokenizer max → equal prefix length across chunks
            pad = torch.cat(pads)
            layers = [(torch.cat([lc[L][0] for lc in lays]), torch.cat([lc[L][1] for lc in lays]), lays[0][L][2])
                      for L in range(len(lays[0]))]
            return pad, layers

        def hyb(P: tuple, pairs: list[tuple[int, int, tuple]]) -> tuple[Any, list]:
            """batched hybrid caches: for each (i base, j source, spec) base i's cache with j's K/V at spec."""
            pad, layers = P
            n = pad.shape[1]
            I = torch.tensor([p[0] for p in pairs], device=pad.device)
            Jx = torch.tensor([p[1] for p in pairs], device=pad.device)
            out_l = []
            for L, (k, v, sw) in enumerate(layers):
                msk = torch.zeros(len(pairs), 1, n, 1, dtype=torch.bool, device=pad.device)
                for r, (_, _, (lays, (p0, p1))) in enumerate(pairs):
                    if lays is None or L in lays:
                        msk[r, 0, p0 : min(p1, n)] = True
                out_l.append((torch.where(msk, k[Jx], k[I]), torch.where(msk, v[Jx], v[I]), sw))
            padn = torch.stack([pad[j] if (spec[1][1] > TXT0 and spec[0] is None) else pad[i]
                                for i, j, spec in pairs])
            return padn, out_l

        def sample_b(pad: Any, layers: list, noise: Any, chunk: int = 24) -> Any:
            outs = []
            for i in range(0, pad.shape[0], chunk):
                sl = slice(i, i + chunk)
                outs.append(sample(pad[sl], [(k[sl], v[sl], sw) for k, v, sw in layers],
                                   noise.expand(pad[sl].shape[0], -1, -1)))
            return torch.cat(outs)

        def vdiff(layers: list, i: int, j: int, spec: tuple) -> Any:
            lays, (p0, p1) = spec
            return torch.cat([(layers[L][1][j, :, p0:p1] - layers[L][1][i, :, p0:p1]).reshape(-1).float()
                              for L in lays])

        cache: dict[str, Any] = {}
        for fi, fr in enumerate(frames):
            if fr["file"] not in cache:
                cache.clear()
                cache[fr["file"]] = np.load(fr["file"])
            d = cache[fr["file"]]
            call = int(fr["call"])
            cl = [c["cand"] for c in fr["cands"]]
            sents = [goal[t] for t in goal_ids] + [cands[c] for c in cl]
            idx_goal = {t: i for i, t in enumerate(goal_ids)}
            idx_c = {c: 10 + i for i, c in enumerate(cl)}
            noise = noise_for(np.array([fr["fid"]]), np.array([call]), noise_shape, args.seed).cuda()
            with torch.inference_mode():
                P = run_prefix(d, call, sents)
                acts = sample_b(P[0], P[1], noise)
                if fi == 0:
                    ob = batch_for(d, call, sents[:1])
                    ref_a = policy.predict_action_chunk(ob, noise=noise)[:, :, :7].float()
                    checks.append(dict(check="sampler_vs_policy", max_abs=float((ref_a - acts[:1]).abs().max())))
                pairs, keys = [], []
                for c in fr["cands"]:
                    ref, src = c["ref"], c["src"]
                    if not ref:
                        continue
                    i_ref, j_c = idx_goal[ref[0]], idx_c[c["cand"]]
                    for hname, spec in HYB.items():
                        pairs.append((i_ref, j_c, spec))
                        keys.append((c["cand"], hname))
                    for s_ in src:
                        if s_ != ref[0]:
                            pairs.append((i_ref, idx_goal[s_], HYB["img"]))
                            keys.append((c["cand"], f"code_src{s_}"))
                    if fi == 0:
                        pairs.append((i_ref, j_c, (None, (0, 10**6))))
                        keys.append((c["cand"], "all"))
                hacts = sample_b(*hyb(P, pairs), noise) if pairs else None
            A = acts.reshape(len(sents), -1).double().cpu().numpy()
            H = {k: hacts[i].reshape(-1).double().cpu().numpy() for i, k in enumerate(keys)} if pairs else {}
            act_store[f"f{fr['fid']}"] = acts.cpu().numpy().astype(np.float32)
            if fi == 0 and pairs:
                for c in fr["cands"]:
                    if (c["cand"], "all") in H:
                        checks.append(dict(check="hybrid_all_eq_C", max_abs=float(
                            np.abs(H[(c["cand"], "all")] - A[idx_c[c["cand"]]]).max())))
            near_all = {}
            for c in fr["cands"]:
                cc, ref, src = c["cand"], c["ref"], c["src"]
                aC = A[idx_c[cc]]
                dist = {t: float(np.linalg.norm(aC - A[idx_goal[t]])) for t in goal_ids}
                order = sorted(dist, key=dist.get)
                row = dict(part=fr["part"], fid=fr["fid"], task=fr["task"], init=fr["init"], call=call,
                           judge=fr["judge"], cand=cc, ref=ref[0] if ref else None,
                           src=";".join(map(str, src)), nearest=order[0], nearest2=order[1],
                           d_nearest=dist[order[0]])
                for t in goal_ids:
                    row[f"dist_t{t}"] = dist[t]
                if ref:
                    aR = A[idx_goal[ref[0]]]
                    dC = aC - aR
                    nR = np.linalg.norm(aR)
                    row["rel"] = float(np.linalg.norm(dC) / nR)
                    dd = float(dC @ dC)
                    for hname in HYB:
                        dx = H[(cc, hname)] - aR
                        row[f"path_{hname}"] = float(dx @ dC) / max(dd, 1e-12)
                    srcs = [s_ for s_ in src if s_ != ref[0]]
                    if srcs:
                        aS = np.mean([A[idx_goal[s_]] for s_ in srcs], axis=0)
                        ax = aS - aR
                        aa = float(ax @ ax)
                        row["rel_src"] = float(np.linalg.norm(ax) / nR)
                        row["follow"] = float(dC @ ax) / max(aa, 1e-12)
                        row["cos_follow"] = float(dC @ ax) / max(np.linalg.norm(dC) * np.linalg.norm(ax), 1e-12)
                        row["code_C"] = float((H[(cc, "img")] - aR) @ ax) / max(aa, 1e-12)
                        row["code_src"] = float(np.mean([(H[(cc, f"code_src{s_}")] - aR) @ ax for s_ in srcs])) / max(aa, 1e-12)
                        with torch.inference_mode():
                            i_ref = idx_goal[ref[0]]
                            for wname, spec in WRITE.items():
                                vC = vdiff(P[1], i_ref, idx_c[cc], spec)
                                vS = torch.stack([vdiff(P[1], i_ref, idx_goal[s_], spec) for s_ in srcs]).mean(0)
                                row[f"write_cos_{wname}"] = float(torch.nn.functional.cosine_similarity(vC, vS, dim=0))
                                row[f"write_ratio_{wname}"] = float(vC.norm() / vS.norm().clamp(min=1e-12))
                rows.append(row)
                near_all[cc] = order[0]
            if fi % 25 == 0:
                log(f"frame {fi + 1} / {len(frames)} ({fr['part']} {fr['task']} i{fr['init']} c{call}, "
                    f"{len(fr['cands'])} cands)")
    df = pd.DataFrame(rows)
    df.to_csv(out / "rows.csv", index=False)
    np.savez_compressed(out / "actions.npz", **act_store)
    chk = pd.DataFrame(checks)
    print(chk.to_string())
    (out / "run.json").write_text(json.dumps(dict(args=vars(args), frames=len(frames), rows=len(df),
                                                  checks=chk.to_dict("records"), wall_s=time.time() - t_start,
                                                  goal=goal), indent=1))
    log(f"done: {len(df)} rows, {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
