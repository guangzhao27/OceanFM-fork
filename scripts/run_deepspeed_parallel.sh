#!/bin/bash
#SBATCH --qos=regular
#SBATCH --time=1:00:00
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=4
#SBATCH --constraint=gpu
#SBATCH --gpus-per-node=4
#SBATCH --account=m4259_g

cd /pscratch/sd/g/gzhao27/OFM
source ~/anaconda3/etc/profile.d/conda.sh
conda activate OFM

# PyTorch memory optimization
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128,expandable_segments:True"

# Set number of GPUs to use
NUM_GPUS=1
NUM_NODES=1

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
srun deepspeed scripts/ds_toy_train.py

echo "========================================"
echo "Training completed"
echo "========================================"
