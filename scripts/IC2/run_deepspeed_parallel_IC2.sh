#!/bin/bash
#SBATCH -p csi
#SBATCH -t 1-00:00:00
#SBATCH --account csiml
#SBATCH --nodes 2
#SBATCH --ntasks-per-node 1
#SBATCH --qos csi
#SBATCH --gres=gpu:4
#SBATCH --nodelist=amphost[003-004]

cd /hpcgpfs01/scratch/nmaheshwa/OceanFM
source ~/.bashrc
conda activate OFM

model_stage=$1 # XS, S, M
lr=$2
N=$3 # 4, 9, 14
project_name=$4
resume_checkpoint_path=$5
epochs=$6
run_name=$7 # Run name passed from submit_jobs.sh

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
echo "Run name: $run_name"
echo ""
BASE="/hpcgpfs01/scratch/nmaheshwa/OASIS-zarr"
TRAIN_LIST=$BASE/train_file_list.txt
TEST_LIST=$BASE/test_file_list.txt
TRAIN_FILES=$(head -n $N $TRAIN_LIST | \
  sed "s|^|\"$BASE/|" | sed 's|$|"|' | \
  paste -sd, -)
TEST_FILES=$(sed "s|^|\"$BASE/|" $TEST_LIST | sed 's|$|"|' | paste -sd, -)
# wandb online
export WANDB_MODE=offline

srun --ntasks=$NUM_NODES \
     --ntasks-per-node=1 \
     torchrun \
         --nnodes=$NUM_NODES \
         --nproc_per_node=4 \
         --rdzv_backend=c10d \
         --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
         scripts/ds_multi_file_train.py \
            xarray.external_stats_path="$BASE/oasis_averaged_summary_statistics.nc" \
            xarray.ocean_mask_2d_path="$BASE/masks/2d_valid_ocean_mask_from_data.nc" \
            xarray.ocean_mask_3d_path="$BASE/masks/3d_valid_ocean_mask_from_data.nc" \
            xarray.land_mask_2d_path="$BASE/masks/2d_land_mask.nc" \
            xarray.land_mask_3d_path="$BASE/masks/3d_land_mask.nc" \
            xarray.atmosphere_mask_2d_path="$BASE/masks/2d_atmosphere_mask.nc" \
            xarray.atmosphere_mask_3d_path="$BASE/masks/3d_atmosphere_mask.nc" \
            "xarray.data_paths=[$TRAIN_FILES]" \
            "xarray.heldout_test_path=[$TEST_FILES]" \
            xarray.train_frac=0.95 \
            xarray.val_frac=0.05 \
            aurora_model.stage=$model_stage \
            training.batch_size=1 \
            training.lr=$lr \
            training.epochs=1 \
            training.max_steps=null \
            training.val_every=500 \
            training.log_every=10 \
            wandb.run_name=$run_name \
            wandb.project=$project_name \
            xarray.normalise_inputs=true \
            xarray.normalise_targets=true \
            training.resume_checkpoint_path=$resume_checkpoint_path \
            

train_exit_code=$?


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

if [ $train_exit_code -eq 0 ]; then
  echo "========================================"
  echo "Training completed"
  echo "========================================"
else
  echo "========================================"
  echo "Training failed with exit code: $train_exit_code"
  echo "========================================"
  exit $train_exit_code
fi
