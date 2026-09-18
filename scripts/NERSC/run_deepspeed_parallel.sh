#!/bin/bash
#SBATCH --qos=regular
#SBATCH --time=24:00:00
#SBATCH --constraint=gpu
#SBATCH --account=m4259_g
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4

cd /pscratch/sd/g/gzhao27/OFM
source /pscratch/sd/g/gzhao27/anaconda3/etc/profile.d/conda.sh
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

# Set Triton cache to avoid NFS/lustre issues
export TRITON_CACHE_DIR="/pscratch/sd/g/gzhao27/.triton"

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

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_NODELIST" | head -n 1)
export MASTER_PORT=29500

echo "MASTER_ADDR = $MASTER_ADDR"
echo "MASTER_PORT = $MASTER_PORT"
echo "Run name: $run_name"
echo ""

BASE="/global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files_with_wind"
TRAIN_LIST=$BASE/train_file_list.txt
TEST_LIST=$BASE/test_file_list.txt
TRAIN_FILES=$(head -n $N $TRAIN_LIST | \
  sed "s|^|\"$BASE/|" | sed 's|$|"|' | \
  paste -sd, -)
TEST_FILES=$(sed "s|^|\"$BASE/|" $TEST_LIST | sed 's|$|"|' | paste -sd, -)
wandb offline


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
            training.batch_size=16 \
            training.lr=$lr \
            training.epochs=$epochs \
            training.val_every=2000 \
            training.log_every=50 \
            wandb.run_name=$run_name \
            wandb.project=$project_name \
            xarray.normalise_inputs=true \
            xarray.normalise_targets=true \
            training.resume_checkpoint_path=$resume_checkpoint_path

train_exit_code=$?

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
