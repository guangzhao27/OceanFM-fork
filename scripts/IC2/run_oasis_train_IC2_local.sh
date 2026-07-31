#!/bin/bash
#SBATCH -p csi
#SBATCH -t 24:00:00
#SBATCH --account csiml
#SBATCH --nodes 2
#SBATCH --ntasks-per-node 1
#SBATCH --qos csi
#SBATCH --gres=gpu:4

cd /hpcgpfs01/scratch/nmaheshwa/OceanFM
source ~/.bashrc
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
export TRITON_CACHE_DIR=/sdcc/u/nmaheshwa/scratch/triton_cache
mkdir -p "$TRITON_CACHE_DIR"

# get number of GPUs and nodes from slurm
NUM_GPUS=$SLURM_GPUS_PER_NODE
NUM_NODES=$SLURM_NNODES

echo "========================================"
echo "DeepSpeed Multi-GPU Training"
echo "========================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPUs: $NUM_GPUS"
echo "Nodes: $NUM_NODES"
echo "Config: configs/deepspeed_config.yaml"
echo "========================================"

# Run with DeepSpeed launcher
# deepspeed scripts/ds_toy_train.py

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_NODELIST" | head -n 1)
export MASTER_PORT=29500

echo "MASTER_ADDR = $MASTER_ADDR"
echo "MASTER_PORT = $MASTER_PORT"


RUN_NAME="wmb_$(date +%Y%m%d_%H%M%S)_${model_stage}_${lr}_${N}_${SLURM_JOB_ID:-nojid}"
echo "Run name: $RUN_NAME"

BASE="/hpcgpfs01/scratch/nmaheshwa/OASIS-zarr"
TRAIN_LIST=$BASE/train_file_list.txt
TEST_LIST=$BASE/test_file_list.txt
TRAIN_FILES=$(head -n $N $TRAIN_LIST | \
  sed "s|^|\"$BASE/|" | sed 's|$|"|' | \
  paste -sd, -)
TEST_FILES=$(sed "s|^|\"$BASE/|" $TEST_LIST | sed 's|$|"|' | paste -sd, -)
wandb offline


deepspeed scripts/ds_oasis_train.py \
            xarray.external_stats_path="$BASE/oasis_averaged_summary_statistics.nc" \
            xarray.ocean_mask_2d_path="$BASE/masks/2d_valid_ocean_mask_from_data.nc" \
            xarray.ocean_mask_3d_path="$BASE/masks/3d_valid_ocean_mask_from_data.nc" \
            xarray.land_mask_2d_path="$BASE/masks/2d_land_mask.nc" \
            xarray.land_mask_3d_path="$BASE/masks/3d_land_mask.nc" \
            xarray.atmosphere_mask_2d_path="$BASE/masks/2d_atmosphere_mask.nc" \
            xarray.atmosphere_mask_3d_path="$BASE/masks/3d_atmosphere_mask.nc" \
            "xarray.data_paths=[$TRAIN_FILES]" \
            "xarray.heldout_test_path=[$TEST_FILES]" \
            "xarray.var_2d_names=[]" \
            "xarray.var_3d_names=['thetao', 'so']" \
            "xarray.static_names=[]" \
            "xarray.static3d_names=['ocean_mask_3d']" \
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
            training.resume_checkpoint_path=$resume_checkpoint_path \
            


# srun --ntasks=8 \
#      --ntasks-per-node=4 \
#      deepspeed \
#         --num_nodes=2 \
#         --num_gpus=4 \
#         scripts/ds_toy_train.py
# srun --ntasks=$NUM_NODES --ntasks-per-node=4 bash -c 'torchrun --nnodes=$NUM_NODES --nproc_per_node=4 --rdzv_backend=c10d --rdzv_endpoint=$MASTER_ADDR:29500 scripts/ds_toy_train.py'

# srun --qos=regular --time=0:30:00 --nodes=1 --ntasks-per-node=1 --gpus-per-node=4 bash -c '
#   torchrun --nnodes=1 --nproc_per_node=4 --rdzv_backend=c10d --rdzv_endpoint=$MASTER_ADDR:29500 \
#     scripts/ds_toy_train.py
# '

echo "========================================"
echo "Training completed"
echo "========================================"
