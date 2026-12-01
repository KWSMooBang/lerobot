# Shortcut testbed: policy server + benchmark batteries (T010)

Shared design: `/outputs/VLA-shortcut-exps/tasks/TESTBED_DESIGN.md`. Any lerobot checkpoint (registry id, local
`pretrained_model` dir, or hub id) is served by one process per GPU; benchmarks connect as clients from
their own venvs; results land in the standard run-dir layout and are compared with `sc-report`.

## Evaluate a new model (3 lines)

```bash
scripts/shortcut/bench/sc-bench --ckpt tb-smolvla-a --battery quick --dry-run      # plan + time estimate
scripts/shortcut/bench/sc-bench --ckpt tb-smolvla-a --battery quick [--gpus 0,1,2,3] [--clients-per-gpu 8]
scripts/shortcut/bench/sc-report --runs tb-smolvla-a,pi05lib                        # tables, videos, manifest
```

- `--ckpt`: an id in `<out-root>/ckpt_registry.tsv` (sc-train / T011 adds rows; the file is created with
  `pi05lib` and `pi05base` if missing), a local checkpoint dir, or a hub id. `notes: adapter=<ckpt>` in the
  registry = LIBERO adapter (config + processors from that finetune, weights from the checkpoint; pi05base).
- `--out-root` (default `$SC_OUT_ROOT` or `/outputs/VLA-shortcut-exps`): `runs/<run-id>/`, `results.tsv`,
  `ckpt_registry.tsv`, `reports/`. Run id default `bench-<ckpt_id>-<battery>`. Same command again = resume.
- Same commands on the 4×A100 server and here (GPU 0: `--gpus 0`, the default from `CUDA_VISIBLE_DEVICES`).
  `/queue/locks/<uuid>.lock` is flock'ed per GPU when it exists (`--no-gpu-lock` to skip).
- venv: the main one plus `--extra shortcut-bench` (websockets, msgpack; the wrappers pass it).
  `setup_server.sh` already syncs this extra; elsewhere add `--extra shortcut-bench` to your `uv sync`.
- `--tasks 1,8 --episodes 2 --suites libero_goal --only C0,C4` shrink a battery (smoke runs; use a new `--run-id`).
- Straight from training: `sc-train --preset X --run-id R --then-bench quick [--bench-args "--clients-per-gpu 8"]`
  registers R and runs `sc-bench --ckpt R --battery quick` in the same out-root on the same GPUs. Local policy
  plugins (`scripts/shortcut/policies/lerobot_policy_*`) load in the server without `pip install`; a policy whose
  action feature is not 7-d is refused at load. Whole chain on CPU: `scripts/shortcut/e2e_smoke.sh --mock|--cpu`.

## Pick what to run (T019)

```bash
scripts/shortcut/bench/sc-bench --list [--benchmark ours|libero_plus|libero_pro] [--suite libero_goal] [--json]
cp scripts/shortcut/bench/batteries/custom_template.yaml my.yaml        # mix the three benchmarks, every key commented
scripts/shortcut/bench/sc-bench --validate --battery my.yaml           # names checked, no --ckpt needed
scripts/shortcut/bench/sc-bench --ckpt <id> --battery my.yaml --dry-run # per job: episodes, env steps, GPU-h
```

- `--list`: every selectable entry (ours C0–C6 with their variant ids, LIBERO-Plus 7 axes × levels × sub-types with
  registered-variant counts, LIBERO-PRO 5 axes × levels with `instruction_source` / `init_source` options) and what
  each needs installed (`MISSING …` when this machine lacks it). `--json` = the raw `CatalogEntry` list.
- Validation (`core/validate.py`, also run before every plan): unknown benchmark, job key, suite, condition /
  perturbation, level, detail / variant id, option value or task id outside 0-9 stop the run before anything starts,
  all errors listed with the closest known name (`unknown perturbation 'lightning' (did you mean 'lighting'?)`).
  Entries whose install is missing (LIBERO-Plus / PRO venv, PRO environment axis) are skipped with a warning;
  LIBERO-Plus motion blur without libMagickWand is left out of the variant selection (warning). `--dry-run` shows both.
  With `--backend mock` nothing is skipped for missing venvs (the mock env runs in the main interpreter).
- `--dry-run` prints GPU-h per job: pending env steps / (one GPU's env-steps/s with `--clients-per-gpu K`), from the
  time model below; calibrate it with `--est-step-ms`, `--est-infer1-ms`, `--est-beta`, `--est-rpc-ms`, `--est-load-s`.
- `--n-action-steps auto` (default): `n_action_steps=K` in the registry notes, else min(10, checkpoint chunk_size).
  10 is the pi05 LIBERO convention (all earlier runs); a plugin trained with a shorter chunk gets its chunk size.
- `--device cpu`: policy server on CPU and the envs rendered by mesa (llvmpipe, ~100 ms / frame), no GPU lock. For
  checking a new checkpoint end to end on a machine without a free GPU (`e2e_smoke.sh --cpu`); never mixed with GPU
  runs (exec identity `gpu: cpu`).

### Catalog interface (`core/catalog.py`)

Every adapter implements `catalog(suite: str | None) -> list[CatalogEntry]` (all suites when `None`), plus
`key_field` (`condition` for ours, `perturbation` for Plus / PRO) and `job_keys` (the job keys it reads; anything
else in a battery job is an error). One entry = one selectable `(benchmark, suite, key)`:

| field                                        | meaning                                                                                         |
| -------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| `benchmark`, `suite`, `key_field`, `key`     | what a job names: `benchmark: libero_plus, suite: libero_goal, perturbation: camera`            |
| `levels`                                     | allowed `levels:` values (Plus difficulty 1–5 / None, PRO `swap`, `x0.1`…); `[]` = none         |
| `details`                                    | allowed `details:` (Plus sub-types) or ours `variants:` ids                                     |
| `count`, `count_by_level`, `count_by_detail` | selectable items in this suite (None = unknown, e.g. not installed)                             |
| `tasks`                                      | task ids that have the entry (ours C4/C5: tasks with a feasible swap)                           |
| `description`                                | one line: what it changes / which cue it removes                                                |
| `options`                                    | other closed-set job keys (`instruction: clean\|registry`, `instruction_source`, `init_source`) |
| `requires`, `requires_by_detail`             | what the entry / a single detail needs (`libMagickWand (apt libmagickwand-6.q16-6)`)            |
| `missing`, `missing_by_detail`               | the subset this machine lacks → skip + warning                                                  |
| `source`                                     | `builtin`, install version, or the user-variant file (T020 adds user variants to ours)          |

### Exec modes (T004 rule: never pair across them)

| `--clients-per-gpu K` | server      | what it means                                                                                     |
| --------------------- | ----------- | ------------------------------------------------------------------------------------------------- |
| 1 (default)           | `single`    | batch-1 calls, episode's own RNG state restored per call: bit-identical to `run_eval.py`          |
| K > 1                 | `batched-K` | K clients' requests in one call padded to K rows, per-episode noise generators (T004 `batched-N`) |
| (stateful policy)     | `step`      | n_obs_steps > 1 / temporal ensembling / memory: `select_action` per env step, one live episode    |

Measured on GPU 0 (RTX 4090, pi05lib, libero_goal tasks 1/8 × init 0–3, C0 + C4: 24 episodes; outputs in
`/outputs/VLA-shortcut-exps/smoke/T010/`): server single vs `run_eval.py` → success_orig / success_new / t_orig /
t_new / first grasp / n_steps agree 24/24, actions bit-identical in 21/24. The other 3 (long C4 episodes)
first differ at step 130–290; `run_eval.py` against itself differs the same way (8/12 bit-identical, the same
episodes, first difference step 130–290), so this is run-to-run nondeterminism of the existing pipeline, not
the server. Throughput: single 23–26 env-steps/s (≈ in-process), batched-2 38 env-steps/s (221 ms/call).

Each job's `run_meta.json → identity` holds `exec_mode`, GPU model, torch, CUDA and `via: policy_server`;
`metrics.py` and `sc-report` warn when results of different exec modes / GPU models / bench versions are compared.

## Activation recording (T023)

`sc-bench ... --record-activations [DIR]` (no value = `<run_dir>/activations`) starts the policy server with
`--record-activations`: forward hooks (`../serve/activations.py`, pi0 family) record per policy call the T021 features
(`attn_mass`, `attn_head`, `attn_img` f16, `exp_h`, `exp_mlp`, `vlm_h`, `vlm_mlp`, `sig_h`, `act_pred`, `seg_ntok`) plus
hidden-state means (`exp_vec` f16: expert layers 5/11/17 × denoising steps; `vlm_vec`: VLM layers 5/11/17 × agentview /
wrist / task / state) and write one npz per episode at `end` (or connection close) to `DIR/<record_key>.npz`.
`reset` may carry `record_key` (client default `<client name>/<episode id>`; the PRO worker sends `<job_id>/<steps rel>`) and
`record_meta`; the `end` reply carries the npz path, which the PRO worker stores as `activations` in episodes.jsonl.
Hooks only read tensors: actions are bit-identical with recording on and off (24/24 PRO episodes on GPU 1, 4090);
recorded values match the earlier replay extraction (`attn_extract.py`) with r ≥ 0.9999
(`../serve/check_recording.py`). Cost on a 4090: ×1.17 wall time, 0.155 MB per call (≈ 3.6 MB per PRO episode).
Not in `step` exec mode; batched mode drops the padding rows. Tests: `tests/test_activations.py` (CPU, tiny pi0-shaped
model).

## openpi backend (T042)

`sc-bench --policy-backend openpi --ckpt <id> --openpi-src <clone> --openpi-ckpt <dir> [--openpi-venv, --openpi-data-home]`
runs a checkpoint with **openpi's own code** (JAX): the coordinator starts `<venv>/bin/python <clone>/scripts/serve_policy.py
--port P policy:checkpoint --policy.config pi05_libero --policy.dir <dir>` per GPU (`core/openpi_server.py`,
`XLA_PYTHON_CLIENT_PREALLOCATE=false`), and the ours workers talk to it with the clone's `openpi_client`
(`ours/openpi_client.py`), building each request exactly as openpi's `examples/libero/main.py`: 180° rotation +
`resize_with_pad` 224, state = eef pos + `_quat2axisangle` + gripper qpos, prompt = instruction, a new chunk every
`--openpi-replan-steps` (5) actions, render `--openpi-render` (256). The 10 settle steps (`[0]*6+[-1]`) are LiberoEnv's
own. Env side (BDDLs, inits, seeds, goal tracking, step records, videos) is unchanged. `bench_meta.json → hello.openpi`
holds commit, versions, config, checkpoint and client settings; job identities get `via: openpi_server`,
`exec_mode: openpi`. Not supported: `--record-activations`, `--device cpu`, step mode. Test (CPU, the reference is
main.py's own lines cut out with `ast`): `tests/test_openpi_client.py`.

## Layout

| path                        | what                                                                                                                                     |
| --------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `../serve/policy_server.py` | websocket server: `--ckpt`, `--batch`, `--ready-file`; `engine.py` = loading, noise, queues, batching                                    |
| `core/protocol.py`          | wire protocol `sc-policy/1` (hello / reset / infer / end, msgpack + numpy), obs convention                                               |
| `core/client.py`            | `PolicyClient` + `robosuite_obs_to_wire` / `lerobot_libero_obs_to_wire` (numpy, msgpack, websockets)                                     |
| `core/registry.py`          | `ckpt_registry.tsv` read / create / resolve                                                                                              |
| `core/records.py`           | standard episode record (design §2), perturbation dimensions, flock'ed jsonl appends                                                     |
| `core/battery.py`           | battery YAML expansion, dry-run time model                                                                                               |
| `core/catalog.py`           | `CatalogEntry` (what a battery can select), `sc-bench --list` table                                                                      |
| `core/validate.py`          | battery validation against the catalogs (errors with suggestions, skips for missing installs)                                            |
| `render_fix.py`             | T009 env fix for the LIBERO-Plus / PRO installs (sRGB textures in place, L10 init lifts at load)                                         |
| `core/adapters.py`          | benchmark adapter interface + registry (`ADAPTERS`)                                                                                      |
| `core/worker.py`            | generic worker loop (stdin units → `@@result` lines)                                                                                     |
| `core/runner.py`            | `sc-bench` coordinator: servers, worker slots, resume, bookkeeping, `results.tsv`                                                        |
| `core/report.py`            | `sc-report`                                                                                                                              |
| `ours/`                     | our C0–C6 harness as a client (T001 `EpisodeStepper`, dual goals, videos); `condition: custom` = user variants (`../variants/README.md`) |
| `batteries/`                | `quick.yaml`, `full.yaml`, `smoke.yaml`, `custom_template.yaml`, `e2e_smoke.yaml`, `goal15*.yaml`, `variants_examples.yaml`              |

Run dir: `runs/<run-id>/{bench_meta.json, jobs/<job_id>/, servers/gpu<g>.log, workers/*.log, jobs_summary.json,
git_sha, git_dirty, patch.diff, cmd.txt, meta.txt, gpus, STATUS, started_at, ended_at}`. An `ours` job dir is a
T001 run dir (`run_meta.json`, `episodes.jsonl`, `steps/`, `videos/`), so `metrics.py runs/<run-id>/jobs/*`,
`make_compare_video.py` and the P1 analysis scripts work on it unchanged.

## Protocol (`core/protocol.py`, version `sc-policy/1`)

- `hello` → `{policy_type, ckpt, ckpt_id, exec_mode, exec{exec_mode,gpu,torch,cuda}, action_dim: 7, chunk_size,
n_action_steps, image_keys, state_dim: 8, image_orientation: "hf_libero_upright", image_hw, control_mode,
requires_step, protocol_version, inference{...}}`
- `reset {episode_id, episode_seed, instruction}` → new noise stream + empty action queue
- `infer {episode_id, obs{image, image2: uint8 HxWx3, state: float32[8]}, instruction[, step]}` →
  `{actions: float32[n_action_steps, 7], server_ms}`; `step: true` → one action from the server-side queue
- `end {episode_id}` (optional) frees the episode; a closed connection frees all of its episodes.
- Obs convention = training data (HuggingFaceVLA/libero): images upright (raw LIBERO render rotated 180°),
  `image` agentview, `image2` wrist; state = eef pos + axis-angle + gripper qpos. `robosuite_obs_to_wire` does
  this from a raw LIBERO `OffScreenRenderEnv` obs; its numpy axis-angle can differ from lerobot's torch one
  in the last float32 bit (the ours client uses lerobot's step itself). `image_hw` is the render size the
  policy was evaluated with (360 for LIBERO); other sizes are accepted (the policy resizes).

## Adding a benchmark adapter (T012 LIBERO-Plus, T013 LIBERO-PRO)

1. Separate venv in the worktree: `uv venv .venvs/<name> --python 3.x`, install the benchmark + `numpy msgpack
websockets`; report its size. Nothing from lerobot is needed on the client side.
2. `bench/<name>/adapter.py`: subclass `core.adapters.BenchmarkAdapter`, `name = "<benchmark>"`, and implement
   - `job_id(job)`: unique and file-name safe, e.g. `plus-goal-language`;
   - `plan(job, ctx)`: units (a few minutes of work each, e.g. one task × perturbation), with `unit_id`,
     `job_id`, `job_dir`, `benchmark`, `n_episodes`, `n_pending` (episodes not yet in `job_dir/episodes.jsonl`)
     and `est_steps` (env steps, for `--dry-run`); runs in the main venv — shell out to the benchmark venv
     if task lists need it;
   - `prepare(job, plan, ctx, hello)`: write `job_dir/run_meta.json` with an `identity` that includes
     `hello["exec"]` fields + `bench_version`, refuse an existing dir with another identity, and put the
     per-unit constants into `plan.info["unit_common"]`;
   - `worker_cmd(ctx)`: `[<venv python>, <path>/bench/<name>/worker.py]`.
3. `bench/<name>/worker.py`: `sys.path.insert(0, <repo>/scripts/shortcut)`, then
   `from bench.core.worker import run_worker` and `run_worker(run_unit)`; `run_unit(unit, client)` runs the
   unit's episodes (`client.reset` / `client.infer(eid, robosuite_obs_to_wire(obs), instruction)` / `client.end`)
   and appends one record per episode with `core.records.append_jsonl` — T001 fields where they apply +
   `core.records.standard_fields(...)` (`benchmark`, `bench_version` = package version or git sha, `suite`,
   `task_id`, `variant_id`, `perturbation{dimension, level, detail}` with `dimension="none"` for the clean
   baseline, `instruction_original`, `instruction_given`, `success`, `success_orig`/`success_new` if measurable,
   `video` relative to `job_dir`, `seed`, `init_idx`, `model`, `ckpt`). Skip episodes already in the file.
   Imports from `core` must stay numpy / msgpack / websockets only.
4. Register it in `core/adapters.py → ADAPTERS` and add `benchmark: <name>` jobs to `batteries/quick.yaml`
   (shortcut-relevant axes; check `--dry-run` keeps quick ≈ 1 h on 4×A100) and `full.yaml`.
5. Videos: 10 fps, agentview | wrist side by side (512×256 like ours), so `sc-report` can stack clips.
6. Tests: a mock-env unit test (see `tests/test_bench.py`) and a short real run with `--tasks/--episodes`
   under `/outputs/VLA-shortcut-exps/smoke/<task>/` (not runs/ or results.tsv).

## Tests

```bash
uv run --extra shortcut-bench pytest scripts/shortcut/tests/test_bench.py -q    # CPU, mock env + policy
```
