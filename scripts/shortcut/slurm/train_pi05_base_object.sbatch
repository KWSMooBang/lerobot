#!/bin/bash
# π0.5 full fine-tune from lerobot/pi05_libero_base on LIBERO-Object only (454 episodes, 66,984 frames), on the
# IPAI H200 Slurm cluster (partition gpu_default, <= 2 GPUs, <= 3 days per job). Wraps sc-train (preset
# pi05_libero_base, --data-variant suites=object); a resubmitted job with the same RUN_ID resumes from
# checkpoints/last. See scripts/shortcut/slurm/README.md.
#
#   sbatch scripts/shortcut/slurm/train_pi05_base_object.sbatch                       # full run (6000 updates)
#   RUN_ID=pi05base-obj-e6 sbatch scripts/shortcut/slurm/train_pi05_base_object.sbatch --steps 1500
#   any extra args go to sc-train (anything after -- goes to lerobot-train)
#
# Env: SC_SLURM_ENV (default ~/vpd_slurm/env.sh: conda env, /raid paths, HF cache, tokenizer, SBATCH_ACCOUNT),
#      RUN_ID (default pi05base-object), SC_OUT_ROOT (default $RAID_M/sc_out: checkpoints with optimizer state
#      are large), SC_WANDB (auto|online|offline|off, default auto = offline when the node has no W&B login).
#SBATCH -J pi05base-object
#SBATCH -p gpu_default
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-gpu=16
#SBATCH -t 3-00:00:00
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err
set -euo pipefail
source "${SC_SLURM_ENV:-$HOME/vpd_slurm/env.sh}"
activate_env
export HF_HUB_OFFLINE=1
export SC_OUT_ROOT=${SC_OUT_ROOT:-$RAID_M/sc_out}
RUN_ID=${RUN_ID:-pi05base-object}
# sc-train sets CUDA_VISIBLE_DEVICES from --gpus: hand it exactly the GPUs Slurm allocated to this job.
GPUS=${CUDA_VISIBLE_DEVICES:?no GPUs allocated (CUDA_VISIBLE_DEVICES unset)}
echo "[job] $SLURM_JOB_ID on $(hostname), GPUs $GPUS, out-root $SC_OUT_ROOT, run $RUN_ID"
nvidia-smi -L
mkdir -p "$SC_OUT_ROOT"
if [ -e "$SC_OUT_ROOT/runs/$RUN_ID/train/checkpoints/last" ]; then
  echo "[job] checkpoints/last exists -> resume"
  exec python scripts/shortcut/train/sc_train.py --resume --run-id "$RUN_ID" --gpus "$GPUS" \
    --wandb "${SC_WANDB:-auto}" "$@"
fi
exec python scripts/shortcut/train/sc_train.py --preset pi05_libero_base --run-id "$RUN_ID" --gpus "$GPUS" \
  --data-variant suites=object --wandb "${SC_WANDB:-auto}" "$@"
