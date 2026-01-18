#!/bin/bash
#SBATCH --qos=regular
#SBATCH --time=02:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --constraint=gpu
#SBATCH --gpus-per-node=1
#SBATCH --account=m4259_g

cd /pscratch/sd/g/gzhao27/OFM/data_processing
source ~/anaconda3/etc/profile.d/conda.sh
conda activate OFM

python -u /pscratch/sd/g/gzhao27/OFM/data_processing/statistc_generate.py