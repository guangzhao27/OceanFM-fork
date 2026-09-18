#!/bin/bash
#SBATCH --qos=shared
#SBATCH --constraint=cpu
#SBATCH --account=m4259
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --job-name=probe_t05
#SBATCH --output=logs/probe_t05_%j.out
#SBATCH --error=logs/probe_t05_%j.err
#
# T0.5 linear probe (CPU only). Runs the real latents and the rotated-year feature
# null back to back from the cached (sample,row,dim) feature matrix.
# Runs on a compute node because the login node's per-user memory cap has killed
# this (and its watchers) three times.
#
# Usage: sbatch run_probe_amoc_t05.sh <tag>
REPO=/pscratch/sd/g/gzhao27/OFM
cd "$REPO"
set +u
source /pscratch/sd/g/gzhao27/anaconda3/etc/profile.d/conda.sh
conda activate /pscratch/sd/g/gzhao27/conda/OFM_train_gpu_zarr3
set -u
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
TAG=${1:-global_step24750}
D="Agent Report/Experiment data/latents"
ARGS=(--tag "$TAG" --latent-dirs "$D/y2017" "$D/y2018" "$D/y2019" "$D/y2020" "$D/y2021" "$D/y2022"
      --leads 5 10 15 30 --k-list 10 30 100 300
      --feature-cache "$D/features_atl_rows_${TAG}.npy")
echo "===== REAL ($TAG) ====="
python -u scripts/probe_amoc_t05.py "${ARGS[@]}"
echo
echo "===== NULL: rotated-year features ($TAG) ====="
python -u scripts/probe_amoc_t05.py "${ARGS[@]}" --null-rotate-years
