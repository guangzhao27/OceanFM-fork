#!/bin/bash
#SBATCH --qos=shared
#SBATCH --time=01:30:00
#SBATCH --constraint=gpu
#SBATCH --account=m4259_g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=64
#SBATCH --job-name=eval_oasis_rollout
#SBATCH --output=logs/eval_oasis_rollout_%j.out
#SBATCH --error=logs/eval_oasis_rollout_%j.err

# ---------------------------------------------------------------------------
# Single-GPU evaluation of a trained OASIS ERA5+GLORYS checkpoint:
#   1. Per-variable val metrics (same val_sampling_rate=0.1 fixed subset as
#      training, with the exclude_vars fix from commit 1a33e27).
#   2. Autoregressive rollout: ERA5 forcing teacher-forced, GLORYS ocean vars
#      self-fed. Writes tables + plots to Agent Report/Experiment data/high-res/.
#
# Uses gpu_shared QOS (not gpu_regular) so a 1-GPU job schedules fast on a
# shared node instead of queueing for an exclusive whole node.
#
# Smoke test (debug QOS, tiny — run this FIRST):
#   sbatch --qos=gpu_debug --time=00:30:00 \
#     scripts/NERSC/run_eval_oasis_rollout.sh checkpoints/oasis_d26_S_run01 \
#     global_step6500 "Agent Report/Experiment data/high-res" 0.01 1 2
#
# Full run:
#   sbatch scripts/NERSC/run_eval_oasis_rollout.sh
# ---------------------------------------------------------------------------

set -uo pipefail

REPO=/pscratch/sd/g/gzhao27/OFM
cd "$REPO"

set +u
source /pscratch/sd/g/gzhao27/anaconda3/etc/profile.d/conda.sh
conda activate /pscratch/sd/g/gzhao27/conda/OFM_train_gpu_zarr3
set -u

# Same fragmentation mitigation the training wrapper uses — without it, the
# rollout loop's per-step 3D-var masked loss/metric ops (large boolean-index
# intermediates) fragment the allocator and CUDA OOM despite total usage
# being well under capacity ("reserved but unallocated" in the error).
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128,expandable_segments:True"

CHECKPOINT=${1:-checkpoints/oasis_d26_S_run01}
TAG=${2:-global_step6500}
OUTPUT_DIR=${3:-Agent Report/high-res}
VAL_SAMPLING_RATE=${4:-0.1}
ROLLOUT_STARTS=${5:-5}
ROLLOUT_STEPS=${6:-10}

# Args 7.. pass straight through. The caller MUST state the checkpoint's
# normalisation scheme (--residual, --depth-indices): the config file still
# carries the Arm-1 default residual_prediction=false, so a residual checkpoint
# evaluated without --residual is silently scored as an absolute-state model.
EXTRA=("${@:7}")

echo "========================================"
echo "eval_oasis_rollout — job $SLURM_JOB_ID"
echo "checkpoint: $CHECKPOINT  tag: $TAG"
echo "output_dir: $OUTPUT_DIR"
echo "val_sampling_rate: $VAL_SAMPLING_RATE  rollout: ${ROLLOUT_STARTS} starts x ${ROLLOUT_STEPS} steps"
echo "========================================"

python scripts/eval_oasis_rollout.py \
    --checkpoint "$CHECKPOINT" \
    --tag "$TAG" \
    --output-dir "$OUTPUT_DIR" \
    --val-sampling-rate "$VAL_SAMPLING_RATE" \
    --rollout-starts "$ROLLOUT_STARTS" \
    --rollout-steps "$ROLLOUT_STEPS" \
    "${EXTRA[@]}"
