# KV-PSG offline check — protocol (written before scoring, 2027-01-03)

Question (VLA-paper): can PSG's grounding term (v − v_g, v_g from the prefix with agentview rows blocked from the
noun-phrase columns, cam1 ↛ name) be reproduced as KV-cache guidance X̂ = X⁺ + γ (X⁺ − X_g) with one expert pass?
Code: scripts/shortcut/kvmask/guide/kvpsg_check.py (run), kvpsg_tab.py (scores). No rollouts.

## Frames
- t0: the wire t = 0 frames of the PoC v2 OOD manifest episodes (poc2_vis first_pro / first_cf, 609; every OOD subset:
  VG_sel, VG_exec, PSG_out, PSG_in, PSG_exec, GUARD, PROBE; no LIBERO frames, so GUARD_LIB / EXEC_LIB are absent).
- pre: the first-close query of the l1617 frame dumps (≤ 20 episodes per task): PP-O t0/6/7/8/9, PP-S t1/t4, PT-S t8,
  CF-S t9/t12. Pre-grasp PSG_in is only PP-O t8; GUARD has no pre-grasp frames. Reported descriptively only.
- Same noise per frame for every condition (seed = crc32 of block / task / init / query).

## Conditions
References: base (full read), psg (configs "psg": v_d + 5 (v − v_g), 3 expert passes), kow_vg (kow_vg_g075), ko_wall,
vlin_γ = v + γ (v − v_g) on the full read (γ = 1, 2, 5; a_vlin = vlin_5).
(a) read cam1 + cam2 (PSG's base read, no text); edit cam1 or img (both cameras); V / Vn (V with per-token norm
    restore) / KV (K and V); layers 0–17 or 8–17; γ = 1, 2, 5 (36 conditions).
(b) full read, every prefix token edited, K and V, layers 0–17, γ = 1, 2, 5; compared with vlin_γ.
Optional: wrist F = ‖V⁺ − V⁻‖_F / ‖V⁺‖_F on cam2, L8–17 mean, V⁻ = img ↛ instr (kow_vg's contrast), AUC vs the 609
t = 0 visibility labels, overall and within task.

## Metrics
r_psg = ⟨a − a_base, a_psg − a_base⟩ / ‖a_psg − a_base‖²; rel = ‖a − a_psg‖ / ‖a_base − a_psg‖; (b) also r against
vlin_γ; first 5 actions (primary) and the full chunk; medians by subset × phase; expert output norm (L8–17) / base.

## Pre-set criteria (t0 frames)
- GO for a PoC rollout: some (a) condition reaches median r_psg ≥ 0.7 (first 5 actions) on PSG_in ∪ PSG_out t0 frames
  AND moves GUARD t0 frames away from base less than psg does (median ‖a − base‖ / ‖a_psg − base‖ < 1).
- NO-GO: every (a) condition stays < 0.5 even at γ = 5. Then: if (b) also falls well short of vlin_γ → PSG's effect is
  output-space extrapolation through the expert nonlinearity (not reachable by KV edits); if (b) matches vlin_γ but (a)
  does not → the missing piece is the text KV / the base read.
- In between (0.5 ≤ best < 0.7): inconclusive, reported as such.
