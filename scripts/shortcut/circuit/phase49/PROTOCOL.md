# Phase 49 (T111b): does a "decoupled" prefix pass still carry the instruction? — protocol

Written 2027-01-02, before any closed-loop episode. The offline smoke (1 pair, 2 frames) had been seen.

## 1. Request

VLA-paper session (2027-01-02 ~15:00; VLA-paper says the user approved GPU 1 there). Spec v3 (C1/C2) treats V^dec
as an instruction-free baseline. KV^dec = a second π0.5 prefix pass whose VLM mask blocks image ↔ content text both
ways: image rows cannot read TC, TC rows cannot read image; TC = the text tokens except `<bos>` and the final `\n`;
the two sinks stay open both ways. Question: through the sinks (TC → sink → image across layers), does the
instruction still reach the image rows?

## 2. Setup

- Model: openpi `pi05_libero` (PyTorch port, as T105). LIBERO prompts are the pi0 format `<bos>{instruction}\n`.
- Masks (additive, every VLM layer 0–17, only in the source pass; `patch_hooks` option `src_block`):
  - dec = rows img / cols tc + rows tc / cols img.
  - V⁻ (kow_vg's prefix edit, VLA-eval configs.json) = rows img / cols instr. `instr` = ko_hooks' rule (the
    instruction tokens without `<bos>` / `\n`; whitespace-only tokens would be left out). The checks log tc − instr.
- Pairs: T110's 30 Goal train pairs (the same for MolmoAct2 and GR00T) + the 10 LIBERO-Object follow pairs of T105.
- Closed-loop (T105 protocol): A's scene and instruction, held-out init 10–19, 10 episodes per pair (400 per
  condition), episode class B > A > other > none (phase26_pairs.outcome). The action expert of A's run reads, at the
  image rows of every layer, the K/V of:
  - `kv_img_dec`: B's dec pass. (1) of the request.
  - `self_dec`: A's own dec pass. Added here: if the dec pass carried no instruction, B's and A's dec passes would
    give the same image K/V, so the B rate with no leak is self_dec's (the instruction-free image K/V may by itself
    drift to B's goal; the offline smoke showed a large open-loop move for A's own dec pass).
  - `kv_img_vm`, `self_vm`: the same with V⁻. (2) of the request; run only if (1) finishes in time.
  - References (not re-run): `kv_img` (B's normal pass), `base_A`, `base_B` from phase43_paper on the same pairs and
    inits.
- Offline (no episodes; A's self rollouts, selection inits 0–4, two pre-grasp calls each, ≤ 10 frames per pair, as
  T109): one batch of rows A, B × normal · dec · V⁻. Attention mass between the groups img · tc · bos · nl per VLM
  layer (head mean, row mean); value norms of bos and nl over the mean image-token value norm; instruction content
  left at the image rows ‖X(B) − X(A)‖ / ‖normal(B) − normal(A)‖ (keys and values, per layer and over all layers,
  pooled as sums of squares); open-loop action projection ⟨a − a_A, a_B − a_A⟩ / ‖a_B − a_A‖² (first 10 of the 50
  steps × 7 dims, frames pooled by ‖d‖², same noise) for the image-row transplants kv_img · kv_img_dec · kv_img_vm ·
  self_dec · self_vm. Layer 0 image K/V do not depend on the text (0/0, reported as empty).

## 3. Statistics and reading (fixed now)

- B rate per set: mean over pairs, CI = two-level bootstrap (pairs, then binomial episodes), 10,000 draws, seed 105.
- Leak = B(kv_img_dec) − B(self_dec), paired by pair, the same bootstrap on the difference. Reading on Goal train 30:
  - CI upper < 0.05 → the dec pass is instruction-free at the image rows for behaviour (T105's "no effect" rule);
  - CI lower > 0 → it leaks; the size is reported as a share of kv_img's effect (B − base_A) / (kv_img − base_A).
  - otherwise → undetermined at this size.
  Object 10 is reported the same way as a second set (no separate decision).
- The same for V⁻ (kv_img_vm − self_vm) if run.
- Also reported: B(kv_img_dec) next to kv_img (0.94 train 30, 0.91 object), and the A / other / none shares.

## 4. Resources

GPU 1 only (VLA-eval's psgfix-wback server stays untouched, ~13 GB). Up to 3 run_eval workers (~11 GB each), GPU 1
keeps ≥ 40 GB free. Order: kv_img_dec, self_dec, then kv_img_vm, self_vm (condition-major). Cut if it runs long.

## 5. Log

- 01-02 15:17 offline smoke (ga0b3, 2 frames): blocked cells carry 0 mass. Its open-loop numbers (kv_img 1.00,
  kv_img_dec 0.83, self_dec 0.74) were wrong: the base_B row was built as A's cache with B's image rows (= kv_img),
  so everything was scaled to kv_img. Fixed (base_B = B's whole cache and padding) before the full run; the smoke
  still showed that A's own dec image K/V move A's actions a lot (→ the self reference).
- 01-02 15:25 offline full run: two restarts for json int64 serialisation and the base_B fix; the final run
  (15:38–15:45) is the only one whose files are kept.
- Check (offline, first frame of every pair): the normal-pass rows of the recording pass equal a plain eager pass of
  the same 6-row batch (relative difference 0.0); an earlier check against a 2-row batch differed by ~1 % (bf16,
  batch size), not used. tc = instr for every prompt (no whitespace-only instruction tokens).
- 01-02 15:40 closed-loop launch needs this session's user approval (auto mode refused a detached GPU run started on
  the peer's request). Not started.
- 01-02 16:00 VLA-paper: the offline leak is enough for its spec C1/C2 decision; closed-loop not urgent (GPU 1 may
  also host the masking session's offline checks). Closed-loop stays on hold until this session's user decides.
