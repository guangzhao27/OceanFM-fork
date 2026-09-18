#!/bin/bash
#SBATCH --qos=regular
#SBATCH --time=20:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --constraint=gpu
#SBATCH --gpus-per-node=1
#SBATCH --account=m4259_g

cd /pscratch/sd/g/gzhao27/OFM
source /pscratch/sd/g/gzhao27/anaconda3/etc/profile.d/conda.sh
conda activate OFM

python -u /pscratch/sd/g/gzhao27/OFM/scripts/tune_hparams.py training.steps=50 training.val_every=10