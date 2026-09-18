#!/bin/bash
#SBATCH --qos=regular
#SBATCH --time=24:00:00
#SBATCH --constraint=gpu
#SBATCH --account=m4259_g
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4

# Usage:
#   sbatch scripts/NERSC/run_era5_glorys_train.sh <stage> <lr> <epochs> <project_name> <resume_ckpt> <run_name>
#
# Example:
#   sbatch scripts/NERSC/run_era5_glorys_train.sh S 5e-4 20 aurora-era5-glorys null era5_glorys_run_01

set -euo pipefail

cd /pscratch/sd/g/gzhao27/OFM
source /pscratch/sd/g/gzhao27/anaconda3/etc/profile.d/conda.sh
conda activate OFM

model_stage=${1:-S}
lr=${2:-5e-4}
epochs=${3:-20}
project_name=${4:-aurora-era5-glorys}
resume_checkpoint_path=${5:-null}
run_name=${6:-era5_glorys_run}

export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128,expandable_segments:True"
export TRITON_CACHE_DIR="/pscratch/sd/g/gzhao27/.triton"

NUM_GPUS=$SLURM_GPUS_PER_NODE
NUM_NODES=$SLURM_NNODES

ZARR_DIR="/global/cfs/cdirs/m4259/OFM/ERA5_GLORY"
STATS_PATH="${ZARR_DIR}/era5_glorys_stats.nc"
MASK_DIR="/pscratch/sd/g/gzhao27/glorys_data"

echo "========================================"
echo "DeepSpeed ERA5+GLORYS Training"
echo "========================================"
echo "Job ID   : $SLURM_JOB_ID"
echo "Nodes    : $SLURM_NODELIST"
echo "GPUs     : ${NUM_GPUS} x ${NUM_NODES} nodes"
echo "Stage    : $model_stage"
echo "LR       : $lr"
echo "Epochs   : $epochs"
echo "Run name : $run_name"
echo "Config   : configs/era5_glorys_config.yaml"
echo "========================================"

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_NODELIST" | head -n 1)
export MASTER_PORT=29502

echo "MASTER_ADDR = $MASTER_ADDR"
echo "MASTER_PORT = $MASTER_PORT"
echo ""

deepspeed \
    scripts/ds_era5_glorys_train.py \
        xarray.zarr_dir="${ZARR_DIR}" \
        xarray.external_stats_path="${STATS_PATH}" \
        xarray.ocean_mask_2d_path="${MASK_DIR}/glorys_dummy_2d_mask.nc" \
        xarray.ocean_mask_3d_path="${MASK_DIR}/glorys_dummy_3d_mask.nc" \
        aurora_model.stage=$model_stage \
        training.batch_size=4 \
        training.lr=$lr \
        training.epochs=$epochs \
        training.val_every=500 \
        training.log_every=50 \
        training.resume_checkpoint_path=$resume_checkpoint_path \
        training.sampling_rate=1.0 \
        wandb.run_name=$run_name \
        wandb.project=$project_name \
        xarray.normalise_inputs=true \
        xarray.normalise_targets=true

train_exit_code=$?

if [ $train_exit_code -eq 0 ]; then
    echo "========================================"
    echo "Training completed successfully"
    echo "========================================"
else
    echo "========================================"
    echo "Training failed — exit code: $train_exit_code"
    echo "========================================"
    exit $train_exit_code
fi
