#!/bin/bash
#SBATCH --qos=regular
#SBATCH --time=20:00:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --constraint=gpu
#SBATCH --gpus-per-node=4
#SBATCH --account=m4259_g

cd /pscratch/sd/g/gzhao27/OFM
source ~/anaconda3/etc/profile.d/conda.sh
conda activate OFM

python -u /pscratch/sd/g/gzhao27/OFM/scripts/toy_train.py \
    xarray.history=2 \
    aurora_model.max_history_size=2 \
    training.batch_size=8 \
    training.deepspeed.enabled=true \
    training.deepspeed.config.train_batch_size=8 \
    training.deepspeed.config.zero_optimization.stage=1 \
    wandb.name=toy_ds_stage1_history2