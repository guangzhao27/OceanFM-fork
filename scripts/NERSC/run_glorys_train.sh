#!/bin/bash
#SBATCH --qos=regular
#SBATCH --time=24:00:00
#SBATCH --constraint=gpu
#SBATCH --account=m4259_g
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4

# Usage:
#   sbatch scripts/NERSC/run_glorys_train.sh <stage> <lr> <epochs> <project_name> <resume_ckpt> <run_name>
#
# Example:
#   sbatch scripts/NERSC/run_glorys_train.sh S 5e-4 20 aurora-glorys null glorys_run_01

cd /pscratch/sd/g/gzhao27/OFM
source /pscratch/sd/g/gzhao27/anaconda3/etc/profile.d/conda.sh
conda activate OFM

model_stage=${1:-XXS}           # XS, S, M, L
lr=${2:-5e-4}
epochs=${3:-20}
project_name=${4:-aurora-glorys}
resume_checkpoint_path=${5:-null}
run_name=${6:-glorys_run}

# PyTorch memory optimisation
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128,expandable_segments:True"

# Triton cache — avoid NFS / Lustre issues on Perlmutter
export TRITON_CACHE_DIR="/pscratch/sd/g/gzhao27/.triton"

NUM_GPUS=$SLURM_GPUS_PER_NODE
NUM_NODES=$SLURM_NNODES

GLORYS_ROOT="/global/cfs/cdirs/m4259/GLORYS/GLOBAL_MULTIYEAR_PHY_001_030/cmems_mod_glo_phy_my_0.083deg_P1D-m_202311"
STATS_DIR="/pscratch/sd/g/gzhao27/glorys_data"

echo "========================================"
echo "DeepSpeed GLORYS Training"
echo "========================================"
echo "Job ID   : $SLURM_JOB_ID"
echo "Nodes    : $SLURM_NODELIST"
echo "GPUs     : $NUM_GPUS  x  $NUM_NODES nodes"
echo "Stage    : $model_stage"
echo "LR       : $lr"
echo "Epochs   : $epochs"
echo "Run name : $run_name"
echo "Config   : configs/glorys_config.yaml"
echo "========================================"

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_NODELIST" | head -n 1)
export MASTER_PORT=29501   # distinct from OMIP runs to allow concurrent jobs

echo "MASTER_ADDR = $MASTER_ADDR"
echo "MASTER_PORT = $MASTER_PORT"
echo ""

# srun --ntasks=$NUM_NODES \
#      --ntasks-per-node=1 \
#      torchrun \
#          --nnodes=$NUM_NODES \
#          --nproc_per_node=$NUM_GPUS \
#          --rdzv_backend=c10d \
#          --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
deepspeed \
         scripts/ds_glorys_train.py \
             xarray.glorys_root="$GLORYS_ROOT" \
             xarray.external_stats_path="$STATS_DIR/glorys_dummy_stats.nc" \
             xarray.ocean_mask_2d_path="$STATS_DIR/glorys_dummy_2d_mask.nc" \
             xarray.ocean_mask_3d_path="$STATS_DIR/glorys_dummy_3d_mask.nc" \
             aurora_model.stage=$model_stage \
             training.batch_size=16 \
             training.lr=$lr \
             training.epochs=$epochs \
             training.val_every=1 \
             training.log_every=1 \
             training.resume_checkpoint_path=$resume_checkpoint_path \
             training.sampling_rate=0.1 \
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
