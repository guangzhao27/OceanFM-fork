#!/bin/bash
#SBATCH --qos=shared
#SBATCH --time=01:30:00
#SBATCH --constraint=gpu
#SBATCH --account=m4259_g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=64
#SBATCH --job-name=eval_depth_pers
#SBATCH --output=logs/eval_depth_pers_%j.out
#SBATCH --error=logs/eval_depth_pers_%j.err
#SBATCH --mail-type=END,FAIL,TIME_LIMIT_90
#SBATCH --mail-user=gzhao@bnl.gov

# ---------------------------------------------------------------------------
# 3D variables, model vs persistence, physical units: per-depth MAE profiles and
# spatial MAE maps at surface / 100 m / 1000 m, at lead day 1 and 10.
# Script: scripts/eval_oasis_depth_persistence.py (same rollout + masking as the
# benchmark table). 2 GPUs requested only for host RAM (32 cores/GPU rule);
# one GPU does the work.
#
# Usage:
#   sbatch scripts/NERSC/run_eval_oasis_depth_persistence.sh <ckpt_dir> <tag> [starts] [flags...]
# Args 4.. pass straight through; the caller MUST state the checkpoint's scheme:
#   sbatch scripts/NERSC/run_eval_oasis_depth_persistence.sh \
#       checkpoints/_probe_arm3 global_step24750 5 --residual --depth-indices config
# ---------------------------------------------------------------------------

set -uo pipefail

REPO=/pscratch/sd/g/gzhao27/OFM
cd "$REPO"

set +u
source /pscratch/sd/g/gzhao27/anaconda3/etc/profile.d/conda.sh
conda activate /pscratch/sd/g/gzhao27/conda/OFM_train_gpu_zarr3
set -u

export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128,expandable_segments:True"

CHECKPOINT=${1:?checkpoint dir required}
TAG=${2:?tag required}
STARTS=${3:-5}
EXTRA=("${@:4}")

echo "depth/persistence — job $SLURM_JOB_ID | $CHECKPOINT $TAG | ${STARTS} starts | ${EXTRA[*]}"
python scripts/eval_oasis_depth_persistence.py \
    --checkpoint "$CHECKPOINT" --tag "$TAG" \
    --rollout-starts "$STARTS" \
    "${EXTRA[@]}"
