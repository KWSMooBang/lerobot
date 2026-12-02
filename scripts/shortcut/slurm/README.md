# Slurm (IPAI H200 cluster)

Cluster rules (IPAI guide): partition `gpu_default`, at most 2 GPUs and 3 days per job, GPU minutes are charged as
GPUs x wall time, jobs only through `srun`/`sbatch`, large data and models under `/raid/datasets` and `/raid/models`.
Paths, conda env and the lab account come from `~/vpd_slurm/env.sh` (copied from
`/outputs/VLA-shortcut-exps/slurm/vpd/`; override with `SC_SLURM_ENV=<file>`).

## π0.5 from `lerobot/pi05_libero_base`, LIBERO-Object only (full fine-tune)

`train_pi05_base_object.sbatch` = `sc-train --preset pi05_libero_base --data-variant suites=object` on 2 GPUs:
official LIBERO recipe (bf16, gradient checkpointing, compile, AdamW 2.5e-5 cosine to 2.5e-6, effective batch 256 =
32/GPU x 2 GPUs x accum 4, 6000 updates). Object = 454 episodes, 66,984 frames, so 6000 updates is ~23 epochs
(`--steps 1500` gives the official run's ~5.6 epochs). Normalization stats are the full dataset's (sc-train data
variants never change them), as in `lerobot/pi05_libero_finetuned`.

```bash
# login node, once: the starting weights (14 GB) into the HF cache on /raid
source ~/vpd_slurm/env.sh && conda activate vpd
python -c "from huggingface_hub import snapshot_download as d; print(d('lerobot/pi05_libero_base'))"

cd ~/VLA-shortcut-exps
# plan + config check on CPU (no GPU minutes)
python scripts/shortcut/train/sc_train.py --preset pi05_libero_base --run-id check --gpus 0,1 \
  --data-variant suites=object --wandb off --dry-run
# smoke: 10 updates, no compile, separate run id
RUN_ID=smoke-pi05base-obj sbatch -t 01:00:00 scripts/shortcut/slurm/train_pi05_base_object.sbatch \
  --steps 10 --no-register -- --policy.compile_model=false --save_freq=40
# full run; resubmitting with the same RUN_ID resumes from checkpoints/last
sbatch scripts/shortcut/slurm/train_pi05_base_object.sbatch
```

Output: `$RAID_M/sc_out/runs/<RUN_ID>/` (`train.log`, `loss.tsv`, `run_meta.json`,
`checkpoints/<step>/pretrained_model`), registry line in `$RAID_M/sc_out/ckpt_registry.tsv`.
