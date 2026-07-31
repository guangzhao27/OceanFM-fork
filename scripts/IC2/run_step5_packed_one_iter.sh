#!/bin/bash
#SBATCH -p csi
#SBATCH -t 00:30:00
#SBATCH --account csiml
#SBATCH --nodes 1
#SBATCH --ntasks-per-node 1
#SBATCH --qos csi
#SBATCH --gres=gpu:1
#SBATCH --output=logs/slurm-step5-%j.out

set -euo pipefail

cd /hpcgpfs01/scratch/nmaheshwa/OceanFM
source ~/.bashrc
conda activate /sdcc/u/nmaheshwa/.conda/envs/OFM

export HYDRA_FULL_ERROR=1
export WANDB_MODE=offline

export PYTHONPATH=$PWD
python scripts/step5_packed_real_one_iter.py
