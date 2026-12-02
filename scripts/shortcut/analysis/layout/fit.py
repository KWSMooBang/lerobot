import itertools
import sys

sys.path.insert(0, "/workspace/VLA-shortcut-exps/.claude/worktrees/sc-layout/scripts/shortcut/analysis/layout")
import numpy as np
import scene
from layouts import OBJECT, layouts
from variants.generate import control_env

R = "/outputs/VLA-shortcut-exps/experiments/libero_goal_layout/_raw/layouts"
lays = layouts((0.0, 0.0))
who = {"P04": "cabinet", "P09": "stove", "N5": "cabinet", "N6": "wine rack", "N4": "stove"}
M = 0.015


def fits(b, others):
    if b[0] < -0.49 or b[2] > 0.49 or b[1] < -0.59 or b[3] > 0.59:
        return False
    return all(
        b[2] + M <= o[0] or o[2] + M <= b[0] or b[3] + M <= o[1] or o[3] + M <= b[1] for o in others.values()
    )


for lid, mv in who.items():
    lay = lays[lid]
    p, _ = scene.layout_problem(lay)
    f = f"{R}/{lid}/_fit.bddl"
    open(f, "w").write(p.text())
    env = control_env(f)
    env.seed(44000)
    env.reset()
    fp = scene.footprints(env.env)
    env.close()
    name = OBJECT[mv]
    box = np.array(fp[name])
    others = {k: np.array(v) for k, v in fp.items() if k not in (name, "robot")}
    print(lid, mv, "box", box.round(3).tolist())
    print("   others", {k: v.round(3).tolist() for k, v in others.items()})
    grid = [(round(dx, 2), round(dy, 2)) for dx, dy in itertools.product(np.arange(-0.15, 0.151, 0.01), repeat=2)]
    for name_c, cons in [("any", lambda dx, dy: True), ("dy<=0", lambda dx, dy: dy <= 0), ("dx=0", lambda dx, dy: dx == 0), ("dy=0", lambda dx, dy: dy == 0), ("dx>=0", lambda dx, dy: dx >= 0)]:
        best = None
        for dx, dy in grid:
            if cons(dx, dy) and fits(box + np.array([dx, dy, dx, dy]), others):
                n = float(np.hypot(dx, dy))
                if best is None or n < best[0] - 1e-9:
                    best = (round(n, 3), dx, dy)
        print("  ", name_c, best)
