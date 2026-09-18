#!/bin/bash
#SBATCH --qos=shared
#SBATCH --time=01:30:00
#SBATCH --constraint=gpu
#SBATCH --account=m4259_g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=64
#SBATCH --job-name=eval_mae_table
#SBATCH --output=logs/eval_mae_table_%j.out
#SBATCH --error=logs/eval_mae_table_%j.err

# ---------------------------------------------------------------------------
# Recompute the TRUE validation-loss curve across stored checkpoints.
# The curve recorded during training (and in wandb) is the pre-1a33e27 buggy
# metric, so the only honest curve is a re-evaluation.
#
# 2 GPUs are requested for host-RAM headroom only (1 GPU's compute is used):
# NERSC's shared queue fixes 32 cores/GPU at 1796 MB/core, so 1 GPU caps at
# ~56 GiB — which the ZeRO reconstruction + zarr open alone already consume.
#
#   sbatch scripts/NERSC/run_eval_oasis_val_curve.sh \
#       checkpoints/oasis_d26_S_run01 250,1000,2000,3250,4500,5500,6500 20
# ---------------------------------------------------------------------------

set -uo pipefail
REPO=/pscratch/sd/g/gzhao27/OFM
cd "$REPO"

set +u
source /pscratch/sd/g/gzhao27/anaconda3/etc/profile.d/conda.sh
conda activate /pscratch/sd/g/gzhao27/conda/OFM_train_gpu_zarr3
set -u

# Rollout/eval loops fragment the allocator on full-depth 3D masked ops.
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128,expandable_segments:True"

CHECKPOINT=${1:-checkpoints/oasis_d26_S_run01}
TAG=${2:-global_step6500}
STARTS=${3:-5}
STEPS=${4:-10}

echo "mae table — job $SLURM_JOB_ID | $CHECKPOINT $TAG | ${STARTS} starts x ${STEPS} days"

# Args 5.. pass straight through, so the caller MUST state the checkpoint's
# normalisation scheme (--residual / --single-depth-stat / --depth-indices).
# See the benchmark section of CLAUDE.md: getting these wrong silently evaluates
# the model at the wrong input scale and converts z-scores with the wrong sigma.
EXTRA=("${@:5}")

python scripts/eval_oasis_mae_table.py \
    --checkpoint "$CHECKPOINT" --tag "$TAG" \
    --rollout-starts "$STARTS" --rollout-steps "$STEPS" \
    "${EXTRA[@]}"
