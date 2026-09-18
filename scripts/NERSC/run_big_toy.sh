#!/bin/bash
#SBATCH --qos=regular
#SBATCH --time=20:00:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --constraint=gpu
#SBATCH --gpus-per-node=4
#SBATCH --account=m4259_g

cd /pscratch/sd/g/gzhao27/OFM
source /pscratch/sd/g/gzhao27/anaconda3/etc/profile.d/conda.sh
conda activate OFM

# PyTorch memory optimization
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128,expandable_segments:True"

python -u /pscratch/sd/g/gzhao27/OFM/scripts/toy_train.py \
    xarray.history=2 \
    aurora_model.max_history_size=2 \
    training.steps=10 \
    training.batch_size=1 \
    training.use_small_model=false \
    training.deepspeed.enabled=true \
    training.deepspeed.config.train_batch_size=1 \
    training.deepspeed.config.gradient_accumulation_steps=1 \
    training.deepspeed.config.zero_optimization.stage=2 \
    wandb.name=toy_full_model_zero2 \
    wandb.enabled=false


# pkill -u $USER -f deepspeed