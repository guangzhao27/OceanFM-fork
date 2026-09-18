#!/bin/bash
#SBATCH -A m4259_g
#SBATCH -C gpu&hbm80g
#SBATCH -q shared
#SBATCH -N 1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=64
#SBATCH -t 01:00:00
#SBATCH -J xihe_sample
#SBATCH -o logs/xihe_sample_%j.out
#SBATCH --mail-type=END,FAIL,TIME_LIMIT_90
#SBATCH --mail-user=gzhao@bnl.gov
# XiHe Next-1: run on its own 2019-01-01 sample (+ our-SST/wind variant).
# hbm80g: XiHe full-res inference OOMs a 40 GB A100. 2 GPUs only to buy host RAM under the 32-cores/GPU shared-QOS ratio.
set -euo pipefail
cd /pscratch/sd/g/gzhao27/OFM
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128,expandable_segments:True"
export CUDA_VISIBLE_DEVICES=0
/pscratch/sd/g/gzhao27/conda/xihe_ort/bin/python scripts/xihe/run_xihe_sample.py "$@"
