#!/bin/bash
cd /pscratch/sd/g/gzhao27/OFM
source /pscratch/sd/g/gzhao27/anaconda3/etc/profile.d/conda.sh
conda activate OFM

model_stage=$1 # XS, S, M
lr=$2
N=$3 # 4, 9, 14
project_name=$4
resume_checkpoint_path=$5
epochs=$6

# PyTorch memory optimization
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128,expandable_segments:True"

# Set Triton cache to avoid NFS issues
export TRITON_CACHE_DIR="/pscratch/sd/g/gzhao27/.triton"

# get number of GPUs and nodes (SLURM vars or defaults for interactive run)
NUM_GPUS=${SLURM_GPUS_PER_NODE:-4}
NUM_NODES=${SLURM_NNODES:-1}

echo "========================================"
echo "DeepSpeed Multi-GPU Training"
echo "========================================"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Node: ${SLURM_NODELIST:-localhost}"
echo "GPUs: $NUM_GPUS"
echo "Nodes: $NUM_NODES"
echo "Config: configs/deepspeed_config.yaml"
echo "========================================"

if [ -n "$SLURM_NODELIST" ]; then
    export MASTER_ADDR=$(scontrol show hostnames "$SLURM_NODELIST" | head -n 1)
else
    export MASTER_ADDR=localhost
fi
export MASTER_PORT=29500

echo "MASTER_ADDR = $MASTER_ADDR"
echo "MASTER_PORT = $MASTER_PORT"

RUN_NAME="nersc_$(date +%Y%m%d_%H%M%S)_${model_stage}_${lr}_${N}_${SLURM_JOB_ID:-nojid}"
echo "Run name: $RUN_NAME"

BASE="/global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files_with_wind"
TRAIN_LIST=$BASE/train_file_list.txt
TEST_LIST=$BASE/test_file_list.txt
TRAIN_FILES=$(head -n $N $TRAIN_LIST | \
  sed "s|^|\"$BASE/|" | sed 's|$|"|' | \
  paste -sd, -)
TEST_FILES=$(sed "s|^|\"$BASE/|" $TEST_LIST | sed 's|$|"|' | paste -sd, -)
wandb offline


deepspeed scripts/ds_multi_file_train.py \
            xarray.external_stats_path="$BASE/averaged_summary_statistics.nc" \
            xarray.ocean_mask_2d_path="$BASE/2d_land_mask.nc" \
            xarray.ocean_mask_3d_path="$BASE/3d_land_mask.nc" \
            "xarray.data_paths=[$TRAIN_FILES]" \
            "xarray.heldout_test_path=[$TEST_FILES]" \
            xarray.train_frac=0.1 \
            xarray.val_frac=0.1 \
            aurora_model.stage=$model_stage \
            training.batch_size=1 \
            training.lr=$lr \
            training.epochs=$epochs \
            training.val_every=2000 \
            training.log_every=1 \
            wandb.run_name=$RUN_NAME \
            wandb.project=$project_name \
            wandb.enabled=false \
            xarray.normalise_inputs=true \
            xarray.normalise_targets=true \
            training.resume_checkpoint_path=$resume_checkpoint_path


echo "========================================"
echo "Training completed"
echo "========================================"
