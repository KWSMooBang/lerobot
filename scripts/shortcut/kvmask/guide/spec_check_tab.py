"""Tables for spec_check.py output: python spec_check_tab.py <out dir> (writes t_*.csv, prints them)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
O = Path(sys.argv[1])
L = pd.read_csv(O / "layers.csv")
F = pd.read_csv(O / "frames.csv")
F["grp"] = np.where(F.block == "PP-O", "PP-O", np.where(F.rel == 1, "rel", F.block))


def save(df, name):
    df.to_csv(O / f"{name}.csv")
    print(f"\n== {name}\n{df.round(4).to_string()}")


# (a) |dV|_F / |V+|_F per region and layer (from the C1b pass)
save(L[L.cond == "C1b"].groupby("layer")[["dv_cam2", "dv_cam1", "dv_tc"]].mean(), "t_a_dv")
# (b) action-row attention mass per region, layer, condition
M = L.groupby(["cond", "layer"])[["cam2", "cam1", "sink", "tc", "suffix"]].mean()
save(M, "t_b_mass")
save(L.groupby("cond")[["cam2", "cam1", "sink", "tc", "suffix"]].mean(), "t_b_mass_L8_17")
# (c) attention output norm / base, per layer
on = L.pivot_table(index="layer", columns="cond", values="onorm", aggfunc="mean")
save(on.div(on["base"], axis=0), "t_c_onorm_ratio")
# (d) action distance (first 5 actions, 7 dims, L2) per group
dcols = [c for c in F.columns if c.startswith("d_")]
save(F.groupby("grp")[dcols].mean().T, "t_d_dist")
for x in ("C1b", "C1b_n", "C1_tri", "C2"):
    F[f"near_img_{x}"] = (F[f"d_{x}_ko_img"] < F[f"d_{x}_kow_vg"]).astype(float)
save(F.groupby("grp")[[f"near_img_{x}" for x in ("C1b", "C1b_n", "C1_tri", "C2")]].mean(), "t_d_near_koimg_share")
save(F.groupby(["grp", "phase"])[[f"d_{x}_{y}" for x in ("C1b", "C1_tri") for y in ("ko_img", "kow_vg")]].mean(),
     "t_d_dist_phase")
# check 2: vp_screen axis r = <a - a_wall, a_txtL16 - a_wall> / |a_txtL16 - a_wall|^2 (pooled = sum dot / sum den)
rcols = [c for c in F.columns if c.startswith("r_")]
save(F.groupby("grp")[rcols].median().T, "t_check2_r_median")
# check 3: C2 vs C1_tri, C2w vs kow_vg (run level) and in-layer key-edit effect (same query, K+ vs edited K)
P = L.pivot_table(index="layer", columns="cond", values=["cam1", "cam2", "suffix"], aggfunc="mean")
c3 = pd.DataFrame({
    "C2-C1_tri_cam1_pp": 100 * (P["cam1"]["C2"] - P["cam1"]["C1_tri"]),
    "C2-C1_tri_cam2_pp": 100 * (P["cam2"]["C2"] - P["cam2"]["C1_tri"]),
    "C2-C1_tri_suffix_pp": 100 * (P["suffix"]["C2"] - P["suffix"]["C1_tri"]),
    "C2w-kow_vg_cam2_pp": 100 * (P["cam2"]["C2w"] - P["cam2"]["kow_vg"]),
    "C2w-kow_vg_suffix_pp": 100 * (P["suffix"]["C2w"] - P["suffix"]["kow_vg"]),
})
save(c3, "t_check3_run_level")
rows = []
for c in ("C2", "C2w"):
    d = L[L.cond == c].groupby("layer").mean(numeric_only=True)
    rows.append(pd.DataFrame({
        "cond": c, "in_cam1_pp": 100 * (d.cam1 - d.k_mass_cam1_Kp), "in_cam2_pp": 100 * (d.cam2 - d.k_mass_cam2_Kp),
        "in_suffix_pp": 100 * (d.suffix - d.k_suffix_Kp), "dlog_w_cam1": d.k_dlog_w_cam1, "dlog_u_cam1": d.k_dlog_u_cam1,
        "dlog_w_cam2": d.k_dlog_w_cam2, "dlog_u_cam2": d.k_dlog_u_cam2}))
save(pd.concat(rows).reset_index().set_index(["cond", "layer"]), "t_check3_in_layer")
