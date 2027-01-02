# Phase 50 (T112) stage 0: agentview (cam1) KV by expert layer window — protocol

Written 2027-01-02 17:35, while the frames were being collected and before any offline score was computed.

## 1. Request and approval

- Request: VLA-paper session, 2027-01-02.
- Approval: this session's user said "진행하자" to stage 0 (frame collection + offline scoring, GPU 1).
- Stage 1 rollouts are not part of this. VLA-paper brings stage 0 to the user first.
- Question: on LIBERO(-PRO) the agentview KV both helps (live progress state) and carries the training-position
  shortcut. Do the two sit in different expert layers?
  - Dev / PoC hints, not settled: reading agentview at L0–7 only looks clean; reading it at L8–17 only brings the
    shortcut back.

## 2. Frames (rollouts, the only episodes of stage 0)

- VLA-eval's own PSG runs: `bench/core/runner.py`, `psg_block` / `psg_block_cf` adapters, seed 7, 5 actions per
  query, server batch 6, the blocks' step limits.
  - Started by `frames_run.py` without editing VLA-eval.
  - The runner's server command is pointed at `serve_dumpall.py`: VLA-eval's server with SC_OBS_DUMP widened to every
    query (the original stops at the first close, cap 12).
- Guides: SC_GUIDE = VLA-eval `configs.json` `ko_wall` (the expert reads cam2 only) and `ko_img` (cam1 + cam2), text
  never read.
- Tasks (VLA-paper's selection, ko_img vs ko_wall in the formal runs, n 50), start states 0–4 → 60 episodes per
  guide:
  - help: CF-S t12, L-L t9, L-L t8, PP-G t9, then weaker PT-G t2, PT-G t7, PP-G t8;
  - hurt: PP-O t0, PP-O t7, CF-O t8, CF-O t6, then weaker PP-O t8.
- Check: success on these 60 (task, start) units vs the formal runs' same units (same episode seeds; batch
  composition differs, so small action differences are expected).

## 3. Offline conditions (`phase50_score.py`, no episodes)

- Every query of both guides' episodes.
- Same noise per frame: `torch.Generator(seed · 1000 + query)`, the convention of VLA-eval's `l1617_collect`.
- VLA-eval's `guide_hooks` is imported read-only, so the masks are exactly the rollouts' masks.
- The expert reads cam2 at every layer and no text. Conditions:
  - references: ko_wall, ko_img, kow_vg_g075;
  - (a) `add_L<i>`: cam1 at expert layer i only, i = 0..17;
  - (b) `minus_W<a>-<b>`: cam1 at every layer except one 2-layer window (9 windows).
- Score r = ⟨a − a_ko_wall, a_ko_img − a_ko_wall⟩ / ‖a_ko_img − a_ko_wall‖².
  - Computed on the action chunk: first 7 dims, all 50 rows. This is l1617's r.
  - Frames with ‖a_ko_img − a_ko_wall‖² ≤ 1e-6 are left out of the medians.
- Reported per condition, split by group (help · hurt) × phase (pre · post grasp):
  - median r with its quartiles;
  - pooled r = Σ dot / Σ den.
- Grasp phase: the worker's steps npz `grasped` (both fingers on an object) at the env step before the query. It
  falls back to the first-close query if the steps file is missing.
- Attention: guide_hooks `attn_log` under ko_wall and ko_img gives the action rows' mass per region (cam1 · cam2 ·
  text) and expert layer, after masking. Batches are kept homogeneous in (group, phase).

## 4. Reading (descriptive; fixed now)

- What the request wants to see: conditions that move help-task frames toward ko_img (median r near 1) without moving
  hurt-task frames (median r near 0). Split by pre / post grasp, since the help is expected after the grasp.
- For the single-layer adds (a) and the leave-one-window-out conditions (b), report:
  - the layers / windows with the largest help − hurt gap in median r;
  - whether the gap comes from pre- or post-grasp frames.
- No hypothesis test at stage 0. The result is a screen for stage 1.
- Optional (4) only on the strongest windows, if cheap: cam1 frozen to the episode's first frame (guide_hooks
  `kv_replace` / `cam1_src`), and cam1 mass matched to ko_wall's wrist mass (`mass_swap`). Decided after the main
  table.

## 5. Resources

- GPU 1 only, next to the masking session's poc2-C1b rollout (~15 GB; not touched).
- Two runners (ko_wall, ko_img) in parallel, ~13–15 GB each. GPU 1 keeps ≥ 40 GB free.
- TMPDIR=/data3/woosung/tmp.

## 6. Log

- 01-02 17:20 frames_run ko_wall, 17:27 ko_img. First launch failed (log dir missing for the shell redirect; nothing
  ran).
- Dumps checked: every query is there, including after the first close (e.g. 60 queries, first close at 16).
- 17:40 both runners done: ko_wall 60 episodes / 2,753 queries, ko_img 60 / 2,609 queries (14 min each).
- Reproduction check (section 2): all 120 (guide, task, start) units have the same success as the formal runs
  (ko_wall: psg-ko_wall + psgcf-ko_wall, 34/60 both; ko_img: psg-ko_img + psg2-ko_img + psgcf-ko_img, 33/60 both).
- Scoring smoke (32 frames, every condition through guide_hooks): 351 s, i.e. ~7 h for all 5,362 frames. Its summary
  step crashed (`d.dot` is a DataFrame method; fixed to `d["dot"]`). Outputs kept in `score_smoke_v1/`.
- Change, made before any full-run number was seen: a fast path for the 29 keep-only conditions.
  - One prefix pass per batch; its cache repeated K times (≤ 10 conditions per pass); the expert's pre-hooks mask per
    row and layer the same prefix columns as guide_hooks' keep_only (valid prefix − kept regions, set to
    OPENPI_ATTENTION_MASK_VALUE).
  - guide_hooks still runs ko_wall and ko_img (with attn_log) and kow_vg_g075.
  - The fast path's r uses its own ko_wall / ko_img as reference. kow_vg_g075's r uses guide_hooks' (`ref` column).
  - Check every batch (`score/check.csv`). On the 32-frame smoke: fast vs guide_hooks max |Δa| 0.0010–0.0046 (bf16,
    batch size differs), fast ko_img r on the guide_hooks reference 1.0006 (0.988–1.009), fast ko_wall 0.0003 (±0.014).
  - 43 s for the same 32 frames. Smoke outputs kept in `score_smoke_v2/`.
- `frames()` decompressed each npz member once per query. Fixed to once per file (frame loading ~7 min → ~1 min).
- 17:55 full scoring started on GPU 1 (`score --bs 16`, ~10 GB).
- 18:00 code for optional (4), written while the full run was going (it had loaded the old file; only the new file
  has this). Fast path only; `score --extra ... --tag <t>` writes `score_<t>/`:
  - `frz_<cond>`: <cond>'s reads, cam1 keys / values from the prefix pass of the frame's episode-first query (the
    engine's cam1_src "frozen": the expert's read only).
  - `mB_<cond>`: <cond>'s reads plus, at each layer where cam1 is read, guide_hooks' mass_swap "B" bias (cam1 + cam2
    together get the wrist-only mass, each keeping its own distribution).
  - Smoke (16 frames, tag smoke_extra): frz_ko_img r = 1.000 on the q = 0 frame (its own first frame);
    mB_ko_img vs guide_hooks {ko_img, mass_swap B} max |Δa| 0.0013–0.012 (ko_img vs ko_wall max |Δa| 0.03–2.0).
  - Which windows get (4) is decided from the main table.
- 18:25 the 17:55 full run was stopped by the harness's 30-min background limit at chunk ~101/337; it wrote outputs
  only at the end, so nothing was kept (no number was seen). Changed: resumable parts (`--part k --nparts n`, every
  chunk appended to `score/parts/p<k>of<n>/` with its index in done.txt, `merge` joins them), restarted at 18:29 as
  two parts in parallel with a 2-h limit.
- 18:33 each part held 23.7 GB (GPU 1 at 63 GB, only 17 GB free, under the 40 GB rule). Part 1 stopped (3 chunks
  kept); part 0 goes on alone, part 1 resumes after it, then `merge` (chained in one background job).
- 19:12 part 0 done (169 chunks, 43 min). Looked at its half (every other chunk, 2,687 frames; `score_p0preview/`):
  no condition has a help − hurt gap in median r above 0.06. The single-layer reads that move actions are L14 (pre
  0.30, post 0.17), L12 (post 0.24–0.27) and L0 (pre 0.16), the same in help and hurt.
- Decision for optional (4), made from that preview and before any (4) number: frz_* and mB_* on ko_img, add_L14,
  add_L12, add_L0 (8 conditions). Every other query (`--stride 2`, ~2,700 frames) to keep it ~20 min; tag `extra`.
  Runs after part 1 (GPU 1 memory).
- 19:57 part 1 done; `merge`: 160,860 frame × condition rows (5,362 × 30), check 5,362, attention 674 batches.
  Full table = the preview's picture. Fast-path check over all frames in README.
- Auxiliary, added after the main table was seen: `phase50_boot.py`, episode bootstrap (unit = episode, 70 help /
  50 hurt, resampled within group, seed 112) of the help − hurt gap in median and pooled r, for the conditions named
  in the README. Descriptive.
- 20:00 (4) started (`--kchunk 10`). At chunk 5 GPU 1 showed 42.3 GB used (this run 22 GB; ~8.7 GB of it from a
  process not visible in this container), under the 40 GB-free rule: stopped, resumed at 20:04 with `--kchunk 5`
  and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (5 chunks kept; the pass size only changes bf16 rounding).
  15.4 GB, GPU 1 44.6 GB free. Done 20:30 (2,701 frames × 10 conditions).
- Reading choice for (4), made after seeing it: the q = 0 frames (120) are left out of the (4) table and its
  bootstrap (`--minq 1`), because frz equals the live condition there by construction (r 1.00). The live add_L* /
  ko_img values in that table come from the main run on the same frames.
- Results: `/outputs/VLA-MI/circuit_tracing/phase50_cam1win/README.md`.

# Stage 1: closed-loop rollouts on the key cam1 windows

Written 2027-01-02 ~20:55, before any stage 1 episode.

## 1. Request and approval

- Request: VLA-paper session, after stage 0. It relays its user's instruction "일단 rollout 1번 gpu에서 돌리자고 해".
- Approval in this session: the user chose "start 0–24, 4조건 (Recommended)" and "offline 분석은 rollout 끝난 뒤에
  (Recommended)" (AskUserQuestion).
- Why: stage 0 measured only offline displacement (r). The paper's text-KV layer claims rest on closed-loop success
  counts, so the key cam1 windows need them too.

## 2. Conditions (priority order; two runners on GPU 1, ① + ② first, then ③ + ④)

The expert reads cam2 at every layer and no text, as in stage 0 (VLA-eval guide_hooks keep_only via SC_GUIDE). cam1
is read at:

| id | cam1 layers | question |
|---|---|---|
| ① `c1_L12-13` | 12, 13 | the one window tilted toward help (stage 0) |
| ② `c2_minus12-13` | every layer except 12, 13 | ko_img without that window |
| ③ `c3_L14` | 14 | the pre-grasp carrier |
| ④ `c4_L12-14` | 12, 13, 14 | both carriers |

## 3. Episodes

- Same 12 tasks and help / hurt split as stage 0. Same runner: VLA-eval `bench/core/runner.py`, `psg_block` /
  `psg_block_cf`, seed 7, 5 actions per query, 6 clients, server batch 6, no obs dump.
- Start states 0–24: 300 episodes per condition, 1,200 in all.
- Baselines: the formal runs on the same (block, task, start). The stage 0 check matched all 120 units.
  - ko_wall: psg-ko_wall, psgcf-ko_wall.
  - ko_img: psg-ko_img, psg2-ko_img, psgcf-ko_img.

## 4. Outputs and comparisons (fixed now)

- Per condition, per task and per help / hurt group:
  - success;
  - reach, computed with VLA-eval `kvmask/guide/reach.py` `reached()` (PSG reach-2: first close / first contact on the
    target), imported read-only;
  - for CF blocks, also `training_condition_met`.
- Paired exact McNemar (gain / loss on the same episodes), per group and per task, against ko_wall and against ko_img.
  Also the position between the two: (cond − ko_wall) / (ko_img − ko_wall) per group, from the success counts.
- Reading (descriptive, no correction for multiple comparisons):
  - the request's question is whether a window keeps the help tasks' ko_img gain while not bringing back the hurt
    tasks' ko_img loss;
  - ① vs ② test the L12–13 asymmetry seen offline (help 0.35 vs hurt 0.18 pooled).

## 5. Resources

- GPU 1 only, two runners at a time (~13–15 GB each), ≥ 40 GB kept free. TMPDIR=/data3/woosung/tmp.
- Estimate from the stage 0 frame runs (60 episodes in ~14 min per runner, two in parallel): ~70 min per condition,
  ~2.5 h for the four. Each condition is its own harness-tracked job (2-h limit). The runner resumes a run-id if one is
  stopped.
- After the rollouts: the offline head-level and difference-SVD analysis on the stage 0 frames (user: after).

## 6. Log
- 21:13 ① c1_L12-13 and ② c2_minus12-13 started (stage1_run.py, two runners on GPU 1, ~11 GB each, GPU 1 29.8 GB
  used). The runner's dry run estimates 25 min per condition. The stage 0 frame runs suggest ~70.
- 22:07 ① and ② done (300 episodes each, 54 min; every runner unit 25 episodes). guide logs: spec as written;
  keep_only_steps = 10 × prefix_calls (① 50,040 / 5,004; ② 49,560 / 4,956). 22:08 ③ c3_L14 and ④ c4_L12-14
  started.
- 23:34 ④ done (1.4 h), 23:36 ③ done (1.5 h). Guide logs as written (③ 52,070 / 5,207; ④ 50,070 / 5,007). All four
  conditions × 300 episodes, every episode paired with both formal baselines.
- Auxiliary, added after the summary was seen: `stage1_boot.py`, episode bootstrap of the position per group and of
  its help − hurt gap (unit = (block, task, start), same draws for every condition, seed 112). Descriptive.
- Results: README "Stage 1".

# Stage 1b: head-level offline analysis (after the rollouts)

- VLA-paper asked for an optional offline head-level and difference-SVD analysis on the stage 0 frames. This
  session's user (2027-01-03 00:0x): "SVD는 빼고 head만", frames "query 1개 건너 (Recommended)" (stride 2, 2,701).
- Conditions (`phase50_score.py score --heads --stride 2 --tag heads`, fast path): for l ∈ {0, 12, 13, 14} and query
  head h ∈ 0..7 (one KV head):
  - `hs_L<l>h<h>`: cam1 read at layer l by head h only. Sufficiency, read against add_L<l> (all heads).
  - `hn_L<l>h<h>`: cam1 read everywhere except head h at layer l. Necessity, read against minus1_L<l> (layer l
    off for all heads).
  - References ko_wall, ko_img, add_L<l>, minus1_L<l>. 74 conditions.
- Per-head masking as guide_hooks' head_mask. Check every batch: one hs condition (layer / head cycling) vs
  guide_hooks {keep_only, head_mask}. 16-frame smoke: max |Δa| 0.0012–0.0026, r fast vs guide within 0.006.
- Report per group × phase:
  - median r;
  - the head share hs / add_L<l> and (1 − hn) / (1 − minus1_L<l>), from pooled r as well;
  - the top heads per layer.
  Descriptive, as in the text analysis (L16h3).
- 00:10 full run started on GPU 1.
- 01:16 full run done (171 batches, 4,048 s; frames.csv 199,874 rows, check.csv 2,701). Check: max |Δa| median
  0.0016, 99th percentile 0.0041, 14 frames > 0.01 (max 0.67, frames where a tiny numeric difference changes the
  sampled chunk); r fast vs guide correlation 0.999, mean |Δr| 0.003.
- Tables (`phase50_heads.py` → score_heads/heads.md): L12 = h3 (sufficiency / necessity share 0.95 / 0.86; help
  0.94 / 0.87, hurt 0.96 / 0.83); L14 = h0 0.37 / 0.42, h1 0.31 / 0.26, h3 0.24 / 0.30, h5 0.17 / 0.17; L0 spread
  (h7 0.61 / 0.68, h0 0.46 / 0.31, then h5, h4, h2); L13 too small (add pooled 0.02) to read.
- Auxiliary, added after the tables were seen: `phase50_heads.py --boot` (episode bootstrap of each head's share and
  of the help − hurt gap, as phase50_boot.py; score_heads/heads_boot.csv). L12 h3 gap −0.02 [−0.13, 0.05]; the only
  L12 gap that excludes 0 is h1 (hurt 0.15 [0.06, 0.29] vs help 0.01); L14 gaps all include 0 over all frames.
- Result: the heads that carry cam1's effect are the same in help and hurt; the stage 0 L12 tilt is h3 moving help
  frames more (h3 alone pooled 0.33 vs 0.14). Written to the outputs README "Stage 1b".
