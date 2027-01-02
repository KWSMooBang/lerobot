# Spec v3 offline check (C1 / C2), no rollouts — 2027-01-02

Code: scripts/shortcut/kvmask/guide/spec_check.py (run), spec_check_tab.py (tables t_*.csv); guide_hooks.py gained
regions "sink" (<bos> + last text token, checked = '<bos>', '\n') / "tc" (the other 11 text tokens; π0.5 LIBERO
prompt has no state tokens in the text) and an offline `cache_edit` callable (keep-only pass reads the returned cache).
GPU 1, openpi pi05_libero, same noise per frame (seed · 1000 + query) for every condition.

## Frames
598 wire frames from the kocam1_txtL16_17 frame dumps (l1617/frames), ≤ 20 episodes per task: PP-O t0/6/7/8/9 (300),
PP-S t1/t4 (118), PT-S t8 (60), CF-S t9/t12 (120); phase t0 (200) and the ≤ 2 queries ending at the first-close query
(pre, 398). Groups in the tables: PP-O, rel (PP-S t1, PT-S t8, CF-S t9/t12), PP-S (= t4 here).
Not covered: post-grasp frames (the dumps stop at the first close), L-L / PP-G frames (would need new rollouts), and
the "top-k patches move toward the target" item of check 3 (no per-frame target masks for these frames).

## Definitions (as implemented)
KV^dec = prefix pass with img → tc and tc → img blocked (sinks open). Keys post-RoPE as cached.
- C1b: read cam1 + cam2 + sink at L0-17 (tc masked, renormalised), K⁺; L8-17 values: wrist V⁺ + .75 (V⁺ − V^dec) (no
  rescale), agentview 1.5 V⁺ − 1.15 V^dec, sinks V⁺. C1b_n: wrist rescaled per token to ‖V⁺‖.
- C1b_tc0 (check 2 ii): C1b + tc read at L0-17 with V = 0, K⁺ (mass kept, no renormalisation).
- C1_tri (check 2 iii): C1b + tc read at L8-17 with V = 1.5 (V⁺ − V^dec), K⁺.
- C2: C1_tri + per camera at L8-17 ΔK = K⁺ − K^dec minus its mean over the camera's patches, K = K⁺ + .5 ΔK̂, rescaled
  per patch to ‖K⁺‖. C2w: kow_vg_g075 + the same K edit on cam2 at L8-17 (ΔK from K^dec, not from kow_vg's V⁻ pass).
Masses / output norms: action rows, mean over heads, rows and the 10 denoising steps, expert L8-17.

## Check 1 (C1)
(a) t_a_dv: ‖ΔV‖_F / ‖V⁺‖_F (ΔV = V⁺ − V^dec): wrist .22-.56 (peak L13 .56), agentview .14-.47 (peak L13), tc .86-1.05
    (the decoupled text values are essentially different vectors: 1.5 ΔV_t is ~1.5 × the full text value norm).
(b) t_b_mass (L8-17 mean: wrist / agentview / sink / tc / suffix): base .274/.054/.246/.066/.361; C1b .304/.060/.266/0/.370;
    C1_tri .277/.055/.245/.066/.358; ko_img .450/.098/0/0/.452; ko_wall / kow_vg .53/0/0/0/.47. C1 keeps the sinks'
    ~25 % so its image mass stays at base level (wrist .30 vs kow_vg .53); masking tc only renormalises 6.6 % onto the rest.
(c) t_c_onorm_ratio: C1b / C1_tri 0.91-1.13 × base; ko_img / ko_wall / kow_vg 1.10-1.77 × at L8-13 (no sink mass).
(d) t_d_dist (first 5 actions, 7 dims, L2; PP-O / PP-S t4 / rel): C1b → base .27/.35/.39, ko_img .31/.39/.39, kow_vg
    .19/.30/.34; share of frames nearer ko_img than kow_vg (t_d_near_koimg_share): PP-O C1b .11, C1b_n .13, C1_tri .21,
    C2 .21. → On PP-O C1 sits nearer kow_vg than ko_img (and than base). C1_tri moves away from all references (PP-O
    → base .29, kow_vg .31, ko_img .40). C1b_n ≈ C1b (d .08-.10).

## Check 2 (text controls; on the C1b read)
vp_screen axis r = ⟨a − a_ko_wall, a_txtL16 − a_ko_wall⟩ / ‖a_txtL16 − a_ko_wall‖² (median, all chunk rows; base 1.19 /
1.61 / 1.23, ko_img .07 / .20 / .14, kow_vg .12 / −.11 / .37) — PP-O / PP-S t4 / rel:
(i) C1b .28 / .33 / .60; (ii) C1b_tc0 .40 / −.45 / .64; (iii) C1_tri .92 / .89 / .97.
(b)-(d): (ii) keeps base's tc mass (.066) with zero content; output norm .79-1.07 × base (lowest L16 .79); actions
d(C1b_tc0, C1b) .11 / .19 / .16 — no collapse offline (kow_zero also zeroed the agentview / sinks). (iii) C1_tri
reproduces the L16 text-read effect on the screen axis (r ≈ .9-1) but its chunks are farther from base / ko_img / kow_vg
than C1b's.

## Check 3 (C2 vs C1_tri, C2w vs kow_vg_g075)
t_check3_run_level / t_check3_in_layer (in-layer = same query, edited K vs K⁺):
- suffix mass change: C2 −0.07 … −0.99 pp, C2w −0.26 … −1.24 pp (max L17) → within ±1.5 pp at every layer.
- camera mass: C2 agentview +0.17 … +1.0 pp, wrist −0.38 … +0.74 pp; C2w wrist +0.26 … +1.24 pp.
- logit change q · ΔK_i · scale: attention-weighted (p from K⁺) agentview +.045 … +.19, wrist −.05 … +.05; uniform mean
  agentview +.03 … +.17, wrist +.03 … +.19. The uniform mean is not 0 because the per-patch norm rescale after adding
  .5 ΔK̂ breaks the zero centring. On the wrist the edit raises the logits of patches on average but not of the patches
  already attended (weighted ≈ 0 < uniform), i.e. it spreads wrist attention rather than sharpening it.
- action effect: d(C2, C1_tri) .06-.08, d(C2w, kow_vg) .06-.11 (vs C1b ↔ C1_tri .20-.28): the K edit is small.
- top-k toward target: not done (no target masks for these frames).
