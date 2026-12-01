# T040 sc-vpd — PREREG (written 2026-12-01, before any GPU training)

VPD (adVersarial Parameter Decomposition; Bushnaq et al. 2026, Goodfire, "Interpreting Language Model
Parameters") on the attention weights of pi05lib (`lerobot/pi05_libero_finetuned`). Reference: the vendored
`nano_param_decomp_run.py` (goodfire-ai/param-decomp @ fe8ae9e, MIT; `LICENSE.param-decomp`). Port:
`pi05_vpd.py`, loop: `train.py`, stage 0: `stage0_exactness.py`, CPU tests: `scripts/shortcut/tests/test_vpd.py`.

Scope of this task: stage 0 (wiring + exactness) and a stage-1 smoke (GPU 1, ≤ 0.5 GPU-h) that measures memory
and throughput and estimates the cost of a real run. **No long decomposition run**; the main run's GPU-h is
approved separately.

## 1. Decomposed matrices

| config | matrices | why (our results) |
|---|---|---|
| A | action-expert L16 q, k, v, o (4) | L16 H3 = instruction head (T038) |
| B | expert L12, 13, 14, 16 + VLM (PaliGemma) L3, 4, 8, q/k/v/o each (28) | expert L12–14 wrist/action heads that shift in failures (T038); VLM L3–4, L8 word → object grounding heads (T039) |

Shapes (`nn.Linear` weight is d_out × d_in; no bias): VLM q 2048→2048, k/v 2048→256 (one KV head), o 2048→2048;
expert q 1024→2048, k/v 1024→256, o 2048→1024. Attention matrices are decomposed whole (concatenated heads), as in
the paper; softmax and RoPE are not decomposed.

## 2. Subcomponent counts C

Paper (768-wide LM): q, k 512 (0.67·rank), v, o 1024 (1.33·rank) — ratio 1 : 2. Here every target matrix is
numerically full rank (SVD, `pi05lib`: expert q/o r99.9 ≈ 1009 of 1024, k/v 255 of 256; VLM q/o r99.9 ≈ 1750 of
2048, k/v 255 of 256), so C < rank cannot reach parameter faithfulness (handbook: "keep C at or above the rank").
Rule (`pi05_vpd.default_c`): **q, k: C = rank; v, o: C = 2·rank** (keeps q,k : v,o = 1 : 2, floored at the rank).

| matrix | VLM C | expert C |
|---|---:|---:|
| q | 2048 | 1024 |
| k | 256 | 256 |
| v | 512 | 512 |
| o | 4096 | 2048 |
| per layer | 6912 | 3840 |

Totals: A = 3,840; B = 3·6,912 + 4·3,840 = **36,096** (paper: 38,912). V, U parameters: A 10.4 M, B 122 M (fp32).
After a converged run, read the mean-CI spectrum for the alive/dead cutoff and shrink C to ≈ 2× alive (paper recipe).

## 3. Output divergence D (replaces KL on logits)

One training-style joint forward (prefix + suffix in one pass, as `PI05Pytorch.forward`) at (x_t, t):
x_t = t·ε + (1−t)·a (NOISE_AT_ONE convention), a = normalized ground-truth 50-step action chunk, ε ~ N(0, I)
[50 × 32] and t = Beta(1.5, 1)·0.999 + 0.001 (π0.5's training distribution), **both fixed per sample** by
sha256(`vpd:<seed>:<episode>:<frame>`). Output: velocity v = action_out_proj(final expert norm(suffix))[:, :, :7].

    D(v', v) = mean_{b, k < 50, d < 7} (v'_{bkd} − v_{bkd})² / σ²_d

**Normaliser σ²_d:** per-action-dimension variance of the target velocity over all (sample, token) pairs of a
fixed calibration set of training frames (`--calib-batches` × batch frames, seeded, drawn before training;
recorded in config.json as `velocity_var`). D = 1 ≈ the masked model's error is as large as the spread of the
velocity itself. Dims 7–31 of the 32-d velocity are padding (never trained) and are excluded.
Secondary (optional, eval batches only): final action of the 10-step KV-cache sampler under CI masks.

## 4. Two token streams → one CI transformer

VLM matrices act on the 968 prefix positions (3 × 256 image tokens, the third an empty camera, + 200 text tokens;
≈ 560 valid), expert matrices on the 50 action tokens. CI function = the reference `global_shared_transformer`
over the joint sequence [prefix ; suffix] (≤ 1018 ≤ max_len 1024 positions):

- each position carries its own stream's RMS-normed, concatenated pre-weight activations; implemented as one
  input projection per stream (identical to one projection of the zero-padded concatenation, without the zero
  FLOPs; each stream gets its own bias);
- q/k/v of one layer read the same normed hidden state, which enters **once** (a single projection of the
  concatenation [x; x; x] equals one projection of x with the three weight blocks summed — tested);
- bidirectional attention with RoPE over the joint index; **padding and empty-camera keys are masked**;
- each position outputs CIs only for its own stream's subcomponents (one output head per stream);
- a stream with no decomposed matrix contributes no positions (config A: CI over the 50 action tokens only);
- leaky hard sigmoids as the reference (lower-leaky for masks, upper-leaky for minimality), α = 0.01.

CI size: paper d_model 2048, 8 blocks, 16 heads, FFN 8192 (~400 M block params). Pilot default **d_model 1024, 4
blocks, 8 heads, FFN 4096** (~50 M block params + per-stream in/out projections) to fit 24 GB next to the 3.6 B
bf16 target; the smoke also tries the paper size on B if memory allows.

## 5. Pre-weight activations and the swap

`PiComponentLinear` replaces the `nn.Linear` inside `self_attn` in place, so `compute_layer_complete` (training
joint forward) and the HF Gemma attention (KV-cache inference) call it unchanged. q/k/v read the RMSNorm'd (VLM)
or adaRMS'd (expert) hidden state, o reads the attention output slice of its stream. Target mode = `F.linear`
with the frozen bf16 weight (bit-identical to the original Linear). Component mode computes

    W'x = Wx − [ Σ_c (1 − m_c) U_c V_cᵀ x + (1 − m_Δ) Δ x ],   Δ = W − (VU)ᵀ

which equals the reference's Σ_c m_c U_c V_cᵀ x + m_Δ Δ x algebraically (tested to 1e-5 against
`ref.ComponentLinear` in fp32, values and gradients). Reason: with all masks 1 the bracket is an exact zero, so
"masks 1 + Δ" reproduces the bf16 target bit for bit; the bracket runs in fp32 (autocast off), the sum is cast
back to bf16 (the model's dtype; fp32 for 3.6 B params + activations does not fit 24 GB with the trainer).

Joint forward in the trainer: layers below the first decomposed layer (B: 3, A: 16) and the vision tower run once
per step without grad (`prepare`); every masked forward restarts there with one `torch.utils.checkpoint` per
layer, the layer's mask tensors passed as checkpoint inputs (the recompute sees the same masks).

## 6. Losses and recipe (paper Table "VPD loss terms" + reference `Config`; every value logged in config.json)

| term | value |
|---|---|
| stochastic recon (subset routing: per joint position k ~ U{1..M_stream}, random k-subset of that stream's matrices) | coeff 0.5, S = 1 sample |
| persistent-PGD recon (all matrices) | coeff 0.5; sources per module [B, S_stream, C+1] (scope bsc, persisted across steps); Adam β 0.5/0.99, eps 1e-8; lr 0.01, linear warmup 2.5 %, then constant; 2 inner ascent steps + 1 external = 3 ascents per step |
| importance minimality (L_p, p 2 → 0.4 linear over the run) + frequency (fused, β = 0.5 ⇒ freq coeff = 1e-4) | coeff 2e-4, eps 1e-12; means and sums over **valid positions only** |
| Δ-L2 (faithfulness) | coeff 1e7 (MSE over all decomposed entries) |
| faithfulness warmup | 400 steps AdamW lr 1e-3, wd 0, V/U only |
| main optimizer | AdamW wd 0, lr 5e-5 cosine → 10 %; V/U grad-norm clip 0.01 |
| eval: fresh PGD | one [1, 1, C+1] source per module shared over batch and positions, random init, 20 sign-steps of 0.1 |

Implementation note: the PPGD source gradient is read off the main `total.backward()` (∂total/∂r / 0.5) instead of
a separate `autograd.grad` pass (identical values, tested; one backward fewer).
Frequency term scale: log2(1 + Σ_{b,t} g^p) depends on positions per batch (paper 64 × 512 = 32,768; here B × ≈560
VLM and B × 50 expert positions), so the effective frequency weight differs — to tune with the importance coeff.

Eval metrics per eval batch (held-out episodes): D for masks = ones + Δ (exactness, must be 0), unmasked (ones, no
Δ ≙ kl_unmasked), ci_masked, stoch_masked, random_masked, rounded_masked (CI > 0 → 1), zero_masked; CI-L0 per
matrix and per position (CI > 0 and > 0.1); fresh PGD 20-step (read-outs at 0/5/10/20). **Quality is judged by
fresh-PGD recon + L0, not by CI-masked recon** (handbook).

## 7. Data

LIBERO training frames (HuggingFaceVLA/libero rev 86958911, local copy `/data0/.../libero/hf_libero`, Arrow cache
`/data0/.../libero/hf_cache`) through the policy preprocessor that T015/T031/T034 collection used
(`common.load_policy("pi05", lerobot/pi05_libero_finetuned, ...)` → normalisation, state into the prompt,
tokenizer), with 50-step action chunks (`delta_timestamps`, as lerobot-train). **Held out: 10 % of episodes**,
rule sha256(`vpd-holdout:<seed>:<episode>`) mod 10⁴ < 1000 (seed 0). Training frames drawn uniformly with a
seeded sampler; eval batch = fixed seeded frames from held-out episodes.

## 8. Stage 0 (CPU, then one GPU check)

Bit-exact (`torch.equal`) on held-out frames, config B with random V, U: PI05Pytorch.forward after the swap;
the staged path (prepare + cached prefix + target pass); masks 1 + Δ with grad + checkpoint; the KV-cache
inference chunk (`predict_action_chunk`) in target mode and in component mode with masks 1 + Δ.
Faithfulness warmup on config A (CPU) and on B (GPU smoke): Δ-L2 against the paper's final 2.4e-6 (paper's matrix
scale differs; relative ‖Δ‖²/‖W‖² reported too) and D_unmasked.

## 9. Stage-1 smoke (GPU 1, ≤ 0.5 GPU-h total, `run_gpu.sh` ledger)

A and B, each: faithfulness warmup, a few hundred steps if the step time allows (else fewer — budget first),
one eval with fresh PGD at the end. Measured: step time (median after 2 steps), data time, peak memory, per-phase
peak memory (target pass, CI, PPGD warmup, loss forwards, backward) and static bytes (model, V/U + Adam, CI + Adam,
PPGD state, one [B, S, C] fp32 tensor per stream). Memory levers if B does not fit: smaller batch, smaller CI,
(already on) bf16 target + per-layer checkpointing. Schedules (lr, p) run on `--schedule-steps` = the real run's
length so the smoke sees the first steps of the real schedule, not a compressed anneal (handbook).

Report: stage-0 result, smoke numbers, recommended pilot config (batch, C, steps) with GPU-h for 50k and 100k
steps, what needs tuning (importance coeff first, lr, adversarial lr), risks.

## Addendum A (2026-12-01, after the smoke; results in /outputs/VLA-shortcut-exps/vpd/README.md)
- `PiComponentLinear` now keeps the original weight tensor (no clone). The GPU difference it was meant to fix
  turned out to be lerobot's own: freezing the parameters alone (`freeze_diag.py`, no VPD) changes the GPU
  training forward by max |Δv| 0.0302, the same number every post-install check showed; KV-cache inference is
  unaffected; CPU is bit-exact everywhere. The reference for VPD is the frozen model, against which masks 1 + Δ
  gives D = 0 and max |Δv| = 0 in every GPU eval.
- Smoke findings that change the recommended recipe (not run here): importance coeff 2e-4 collapses CI on both A
  and B (sweep {2e-6 … 2e-4} first); the 400-step faithfulness warmup is eps-limited on B (mean-normalised Δ-L2
  gives grads ~1e-9 < Adam eps 1e-8) → 4,000 warmup steps or eps 1e-12; the paper-size CI does not fit 24 GB.
