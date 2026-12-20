"""Layout-swap counterfactuals in VLABench (T092, after arXiv 2610.20750 Sec. 4.1).

For one scene of a track-1 episode and two candidate objects X, Y (both configured targets somewhere in the track,
i.e. objects the policy was trained to pick) there are four inputs: layout L1 (the episode) or L2 (X and Y's
positions exchanged) × instruction naming X or Y. Ordered (original o, counterfactual c) pairs of three kinds:
  A  layout and instruction both change   (L1·X -> L2·Y): other object, SAME target location
  B  instruction changes, layout kept     (L1·X -> L1·Y): other object, other location
  C  layout changes, instruction kept     (L1·X -> L2·X): same object, other location

  scenes (overlay venv, EGL only): pick --per-task scenes per task (equal instruction token counts first), build L2
         by exchanging X and Y's xy (each keeps its own height and orientation; a chemistry tube's name tag moves
         with it), render both layouts' first frames and check after env.reset() that the two objects really
         traded places (world xy within --tol m). -> scenes/<task>__eNN.npz + scenes.json + preview jpgs.

Object names in instructions follow vlabench_common.candidates (painting = style, poker / mahjong "_" -> " ").
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vlabench_common as vc  # noqa: E402


def seen_targets(cfgs: dict[str, list[dict]], task: str) -> set[str]:
    return {str(c["task"]["target_entity"][0]).lower() for c in cfgs[task]}


def entity_of(task: str, comps: list[dict], cand: str) -> list[str]:
    """component names that move with candidate `cand` (painting: its picture; tube: tube + name tag)."""
    names = [c["name"] for c in comps]
    if task == "select_painting":
        return [f"{cand}_painting"] if f"{cand}_painting" in names else [n for n in names if n.lower() == f"{cand}_painting"]
    out = [cand]
    if f"{cand}_tag" in names:
        out.append(f"{cand}_tag")
    return out


def swap_layout(task: str, cfg: dict, x: str, y: str) -> dict:
    """X and Y's main components trade xy (each keeps its height and orientation); a component that moves with
    one of them (name tag) is shifted by that object's xy displacement."""
    new = copy.deepcopy(cfg)
    comps = {c["name"]: c for c in new["task"]["components"]}
    ex, ey = entity_of(task, list(comps.values()), x), entity_of(task, list(comps.values()), y)
    pa, pb = list(comps[ex[0]]["position"]), list(comps[ey[0]]["position"])
    for group, frm, to in ((ex, pa, pb), (ey, pb, pa)):
        dx, dy = to[0] - frm[0], to[1] - frm[1]
        for n in group:
            p = list(comps[n]["position"])
            comps[n]["position"] = [p[0] + dx, p[1] + dy, p[2]]
    return new


def world_xy(env: Any, names: list[str]) -> dict[str, list[float]]:
    out = {}
    for n in names:
        ent = env.task.entities.get(n)
        out[n] = [float(v) for v in np.asarray(ent.get_xpos(env.physics))[:2]] if ent is not None else None
    return out


def ntok(tk: Any, text: str) -> int:
    from vlabench_policy import prompt_ids

    return int(prompt_ids(tk, text)[1].sum())


def scenes(a: argparse.Namespace) -> None:
    from PIL import Image

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common import load_tokenizer

    tk = load_tokenizer()
    out = Path(a.out)
    (out / "scenes").mkdir(parents=True, exist_ok=True)
    (out / "preview").mkdir(parents=True, exist_ok=True)
    cfgs = vc.track_configs()
    index_path = out / "scenes.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {"scenes": [], "rejected": []}
    done = {(s["task"], s["ep"]) for s in index["scenes"]} | {(s["task"], s["ep"]) for s in index["rejected"]}
    for task in a.tasks.split(",") if a.tasks else vc.TASKS:
        seen = seen_targets(cfgs, task)
        options = []
        for ep, cfg in enumerate(cfgs[task]):
            cands = vc.candidates(task, cfg)
            x = next(iter(cands))
            text = vc.instruction(cfg)
            ys = [c for c in cands if c != x and c.lower() in seen]
            if not ys:
                continue
            nx = ntok(tk, text)
            texts = {c: vc.swap_instruction(text, cands[x]["surface"], cands[c]["surface"]) for c in ys}
            eq = [c for c in ys if ntok(tk, texts[c]) == nx]
            y = (eq or ys)[0]
            options.append({"task": task, "ep": ep, "x": x, "y": y, "text_x": text, "text_y": texts[y],
                            "equal_len": bool(eq), "ntok_x": nx, "ntok_y": ntok(tk, texts[y])})
        options.sort(key=lambda o: (not o["equal_len"], o["ep"]))
        n_have = sum(s["task"] == task for s in index["scenes"])
        for o in options:
            if n_have >= a.per_task:
                break
            if (task, o["ep"]) in done:
                continue
            cfg1 = cfgs[task][o["ep"]]
            cfg2 = swap_layout(task, cfg1, o["x"], o["y"])
            comps = cfg1["task"]["components"]
            moved = entity_of(task, comps, o["x"]) + entity_of(task, comps, o["y"])
            rec: dict[str, Any] = {}
            pos = {}
            try:
                for lay, cfg in (("L1", cfg1), ("L2", cfg2)):
                    env = vc.make_env(task, cfg)
                    (img, sec, wr), ee = vc.observe(env)
                    pos[lay] = world_xy(env, moved)
                    env.close()
                    rec[f"{lay}_image"], rec[f"{lay}_second_image"], rec[f"{lay}_wrist"] = img, sec, wr
                    rec[f"{lay}_ee"] = ee
            except Exception as e:  # e.g. dm_control PhysicsError: the swapped layout does not settle
                print(f"{task}__e{o['ep']:02d}: {type(e).__name__} -> REJECT", flush=True)
                index["rejected"].append({**o, "error": f"{type(e).__name__}: {e}"[:300]})
                index_path.write_text(json.dumps(index, indent=1))
                continue
            ex, ey = entity_of(task, comps, o["x"])[0], entity_of(task, comps, o["y"])[0]
            err = max(float(np.linalg.norm(np.subtract(pos["L2"][ex], pos["L1"][ey]))),
                      float(np.linalg.norm(np.subtract(pos["L2"][ey], pos["L1"][ex]))))
            sep = float(np.linalg.norm(np.subtract(pos["L1"][ex], pos["L1"][ey])))
            same_ee = bool(np.allclose(rec["L1_ee"], rec["L2_ee"]))
            o2 = {**o, "swap_err_m": round(err, 4), "xy_sep_m": round(sep, 4), "same_robot_state": same_ee,
                  "world_xy": pos}
            ok = err <= a.tol and same_ee and sep >= a.min_sep
            tag = f"{task}__e{o['ep']:02d}"
            print(f"{tag} x={o['x']} y={o['y']} eq={o['equal_len']} swap_err={err:.3f} sep={sep:.3f} "
                  f"same_ee={same_ee} -> {'ok' if ok else 'REJECT'}", flush=True)
            if ok:
                np.savez_compressed(out / "scenes" / f"{tag}.npz", **rec)
                for lay in ("L1", "L2"):
                    row = np.concatenate([rec[f"{lay}_image"], rec[f"{lay}_second_image"], rec[f"{lay}_wrist"]], 1)
                    Image.fromarray(row).resize((720, 240)).save(out / "preview" / f"{tag}_{lay}.jpg", quality=85)
                index["scenes"].append(o2)
                n_have += 1
            else:
                index["rejected"].append(o2)
            index_path.write_text(json.dumps(index, indent=1))
        print(f"{task}: {n_have} scenes", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scenes")
    s.add_argument("--out", required=True)
    s.add_argument("--tasks", default="")
    s.add_argument("--per-task", type=int, default=5)
    s.add_argument("--tol", type=float, default=0.03, help="max |xy after reset - intended| (m)")
    s.add_argument("--min-sep", type=float, default=0.04, help="min xy distance of the two objects (m)")
    a = p.parse_args()
    {"scenes": scenes}[a.cmd](a)


if __name__ == "__main__":
    main()
