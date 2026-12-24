# guide_any — model-agnostic KV-masking guidance

Same method as `kvmask/guide_hooks.py` (π0.5), written against "action rows read context columns through attention
sites" so one spec runs on several VLAs. `core.py` = engine (cell selection, guided step), `adapters.py` = per policy.

| policy | sites | regions | checkpoint used |
|---|---|---|---|
| π0 / π0.5 | `guide_hooks.py` (18 shared expert layers) | cam1 · cam2 · cam3 · instr · textrest · … | openpi pi05_libero, RLinf π0.5 CALVIN, VLABench π0.5 |
| GR00T N1.7 | 16 DiT cross-attention blocks (8 text-only, 8 image-only) | text / cam1 · cam2 | nvidia/GR00T-N1.7-LIBERO (`groot:libero`) |
| MolmoAct2 | 36 action-expert cross-attention blocks (one per LLM layer) | cam1 · cam2 · text | allenai/MolmoAct2-LIBERO (`molmoact2:libero`) |
| SmolVLA | 32 layers with an expert layer (self + cross attention) | cam1 · cam2 · text · state | HuggingFaceVLA/smolvla_libero, lerobot/smolvla_vlabench |

Cell selection: `mask` (fixed), `thresh` (share ≥ θ, as π0.5's th05), `thresh_rel` (share ≥ c / n cells), `cum`
(fewest top cells holding a fraction of the influence), `topk`. θ does not transfer across models (π0.5 72 cells,
GR00T 24, SmolVLA 128, MolmoAct2 108; on the smoke observation no GR00T / SmolVLA cell reached 5 %): use cum / topk
/ thresh_rel for cross-model runs.

- Attach: `SC_GUIDE='<json>'` — sc-bench (`serve/engine.py`, lerobot checkpoints via make_policy), CALVIN
  (`calvin/calvin_policy.py`) and VLABench (`vlabench/vlabench_policy.py`) π0.5 wrappers (those two use guide_hooks).
- Check: `python smoke.py --ckpt {HuggingFaceVLA/smolvla_libero | groot:libero | molmoact2:libero}` (w = 0 neutral,
  regions disjoint, masking reaches attention, selection picks cells). All four PASS (2026-12-24).
- Not yet: CAG / PSG prefix terms for non-π0.5 models; sc-bench routing of `groot:libero` / `molmoact2:libero`
  (loaders in `other_models/loaders.py`, copied from the VLA-MI session); CALVIN / VLABench through sc-bench.

## π0 (lerobot/pi0_libero)

π0 / π0.5 stay on `kvmask/guide_hooks.py` (same PaliGemma + Gemma expert, 18 × 4 = 72 cells; CAG / PSG terms work).
π0 reaches it through `common.load_policy` (`--ckpt lerobot/pi0_libero`, SC_GUIDE as for π0.5). Its suffix starts
with a state token, which the mass leaves out. π0's influence is flatter than π0.5's (top cell ≈ 4 % vs ≈ 9–30 %),
so θ 0.05 selects nothing there: use `"cum": 0.2` (≈ π0.5 th05: 3.0 cells/step, Jaccard 0.71 with th05 on the
VLA-MI phase40 states) or `"topk": 3` (Jaccard 0.77). Check: `kvmask/guide/smoke_pi.py --ckpt lerobot/pi0_libero`
(PASS: cum 0.2 → 6.4 cells/step on a synthetic frame; π0.5 openpi:pi05_libero with thresh 0.05 still picks wrist L14/15/17).
