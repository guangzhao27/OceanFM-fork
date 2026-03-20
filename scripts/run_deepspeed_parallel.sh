#!/bin/bash
#SBATCH --qos=premium
#SBATCH --time=0:15:00
#SBATCH --constraint=gpu
#SBATCH --account=m4259_g

cd /pscratch/sd/g/gzhao27/OFM
source ~/anaconda3/etc/profile.d/conda.sh
conda activate OFM

model_stage=L # XS, S, M
lr=5e-4
N=14 # 4, 9, 14
project_name=OFM_deepspeed_test
resume_checkpoint_path=null

# PyTorch memory optimization
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128,expandable_segments:True"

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

N=4
BASE="/global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files_with_wind"
TRAIN_LIST=$BASE/train_file_list.txt
TEST_LIST=$BASE/test_file_list.txt
TRAIN_FILES=$(head -n $N $TRAIN_LIST | \
  sed "s|^|\"$BASE/|" | sed 's|$|"|' | \
  paste -sd, -)
TEST_FILES=$(sed "s|^|\"$BASE/|" $TEST_LIST | sed 's|$|"|' | paste -sd, -)


srun --ntasks=$NUM_NODES \
     --ntasks-per-node=1 \
     torchrun \
         --nnodes=$NUM_NODES \
         --nproc_per_node=$NUM_GPUS \
         --rdzv_backend=c10d \
         --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
         scripts/ds_multi_file_train.py \
            xarray.external_stats_path="$BASE/averaged_summary_statistics.nc" \
            xarray.ocean_mask_2d_path="$BASE/2d_land_mask.nc" \
            xarray.ocean_mask_3d_path="$BASE/3d_land_mask.nc" \
            "xarray.data_paths=[$TRAIN_FILES]" \
            "xarray.heldout_test_path=[$TEST_FILES]" \
            xarray.train_frac=0.8 \
            xarray.val_frac=0.1 \
            aurora_model.stage=$model_stage \
            training.batch_size=1 \
            training.lr=$lr \
            training.epochs=5 \
            training.val_every=2000 \
            training.log_every=50 \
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
