#!/bin/bash
# ============================================================
# run_eval_multistep_rmse.sh
#
# SLURM job to evaluate multi-step (1–12) forecast RMSE of
# OceanFM model checkpoint:
#   wmb_20260309_113944_S_5e-4_14_attempt_3_no_vos / global_step56000
#
# Submit with:
#   sbatch scripts/IC2/run_eval_multistep_rmse.sh
#
# Optional overrides (positional args):
#   $1  rollout_stride  (default 1: evaluate every test starting point)
# ============================================================
#SBATCH -p csi
#SBATCH -t 4:00:00
#SBATCH --account csiml
#SBATCH --nodes 1
#SBATCH --ntasks-per-node 1
#SBATCH --qos csi
#SBATCH --gres=gpu:1
#SBATCH --job-name=ofm_multistep_rmse
#SBATCH --output=slurm-%j-multistep_rmse.out

# ------------------------------------------------------------
# Environment
# ------------------------------------------------------------
cd /sdcc/u/gzhao/scratch/OFM/OceanFM
source ~/.bashrc
conda activate /sdcc/u/gzhao/scratch/conda/OFM

export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128,expandable_segments:True"
export TRITON_CACHE_DIR="/sdcc/u/gzhao/scratch/.triton"

# ------------------------------------------------------------
# Configurable parameters
# ------------------------------------------------------------
CHECKPOINT_PARENT="/sdcc/u/gzhao/scratch/OFM/OceanFM/checkpoints/wmb_20260309_113944_S_5e-4_14_attempt_3_no_vos"
CHECKPOINT_TAG="global_step56000"
MODEL_STAGE="S"
N=14               # number of training files to reference in data_paths
MAX_STEPS=12       # forecast lead times to evaluate (steps 1 to 12)
ROLLOUT_STRIDE=${1:-1}   # stride between rollout starting points (default 1)
MAX_SAMPLES=${2:-1}      # max rollout starting points to evaluate (default 1 for quick test; 0 = all)

BASE="/sdcc/u/gzhao/scratch/OFM/zarr_files_with_wind"
TRAIN_LIST=$BASE/train_file_list.txt
TEST_LIST=$BASE/test_file_list.txt

# Build comma-separated quoted file lists
TRAIN_FILES=$(head -n $N "$TRAIN_LIST" | \
  sed "s|^|\"$BASE/|" | sed 's|$|"|' | \
  paste -sd, -)
TEST_FILES=$(sed "s|^|\"$BASE/|" "$TEST_LIST" | sed 's|$|"|' | paste -sd, -)

OUTPUT_DIR="${CHECKPOINT_PARENT}/multistep_eval"

# ------------------------------------------------------------
# Print job info
# ------------------------------------------------------------
echo "========================================================"
echo "OceanFM: Multi-Step Forecast RMSE Evaluation"
echo "========================================================"
echo "Job ID          : $SLURM_JOB_ID"
echo "Node            : $SLURM_NODELIST"
echo "Checkpoint dir  : $CHECKPOINT_PARENT"
echo "Checkpoint tag  : $CHECKPOINT_TAG"
echo "Model stage     : $MODEL_STAGE"
echo "Max steps       : $MAX_STEPS"
echo "Rollout stride  : $ROLLOUT_STRIDE"
echo "Max samples     : $MAX_SAMPLES"
echo "Output dir      : $OUTPUT_DIR"
echo "========================================================"

# ------------------------------------------------------------
# Run evaluation
# ------------------------------------------------------------
python scripts/IC2/eval_multistep_rmse.py \
    xarray.external_stats_path="$BASE/averaged_summary_statistics.nc" \
    xarray.ocean_mask_2d_path="$BASE/2d_land_mask.nc" \
    xarray.ocean_mask_3d_path="$BASE/3d_land_mask.nc" \
    "xarray.data_paths=[$TRAIN_FILES]" \
    "xarray.heldout_test_path=[$TEST_FILES]" \
    xarray.train_frac=0.8 \
    xarray.val_frac=0.1 \
    aurora_model.stage=$MODEL_STAGE \
    training.batch_size=1 \
    training.resume_checkpoint_path="$CHECKPOINT_PARENT" \
    training.checkpoint_tag="$CHECKPOINT_TAG" \
    training.max_rollout_steps=$MAX_STEPS \
    training.rollout_stride=$ROLLOUT_STRIDE \
    training.max_rollout_samples=$MAX_SAMPLES \
    training.output_dir="$OUTPUT_DIR" \
    training.use_bf16=true \
    training.deepspeed.enabled=false

echo "========================================================"
echo "Evaluation complete."
echo "Results written to: $OUTPUT_DIR/multistep_rmse_${CHECKPOINT_TAG}.csv"
echo "========================================================"
