#!/bin/bash
#SBATCH -p csi
#SBATCH -t 2:00:00
#SBATCH --account csiml
#SBATCH --nodes 1
#SBATCH --ntasks-per-node 1
#SBATCH --qos csi
#SBATCH --gres=gpu:1

cd /sdcc/u/gzhao/scratch/OFM/OceanFM
source ~/.bashrc
conda activate /sdcc/u/gzhao/scratch/conda/OFM

model_stage=$1  # XS, S, M
N=$2            # Number of training files (4, 9, 14)
checkpoint_path=$3  # Path to checkpoint directory

if [ -z "$checkpoint_path" ]; then
    echo "Usage: sbatch run_eval_with_plot.sh <model_stage> <N> <checkpoint_path>"
    echo "Example: sbatch run_eval_with_plot.sh S 14 /path/to/checkpoint"
    exit 1
fi

echo "========================================"
echo "Evaluation Mode - No Training"
echo "========================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Model Stage: $model_stage"
echo "Training Files: $N"
echo "Checkpoint: $checkpoint_path"
echo "========================================"

BASE="/sdcc/u/gzhao/scratch/OFM/zarr_files_with_wind"
TRAIN_LIST=$BASE/train_file_list.txt
TEST_LIST=$BASE/test_file_list.txt

TRAIN_FILES=$(head -n $N $TRAIN_LIST | \
  sed "s|^|\"$BASE/|" | sed 's|$|"|' | \
  paste -sd, -)
TEST_FILES=$(sed "s|^|\"$BASE/|" $TEST_LIST | sed 's|$|"|' | paste -sd, -)

export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128,expandable_segments:True"
export TRITON_CACHE_DIR="/sdcc/u/gzhao/scratch/.triton"

python scripts/IC2/eval_with_plot.py \
    xarray.external_stats_path="$BASE/averaged_summary_statistics.nc" \
    xarray.ocean_mask_2d_path="$BASE/2d_land_mask.nc" \
    xarray.ocean_mask_3d_path="$BASE/3d_land_mask.nc" \
    "xarray.data_paths=[$TRAIN_FILES]" \
    "xarray.heldout_test_path=[$TEST_FILES]" \
    xarray.train_frac=0.8 \
    xarray.val_frac=0.1 \
    aurora_model.stage=$model_stage \
    training.batch_size=16 \
    training.resume_checkpoint_path=$checkpoint_path \
    training.deepspeed.enabled=false

echo "========================================"
echo "Evaluation completed"
echo "Plots saved to: ${checkpoint_path}/evaluation_plots"
echo "========================================"
