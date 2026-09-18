#!/bin/bash
#SBATCH --qos=shared
#SBATCH --time=01:30:00
#SBATCH --constraint=gpu
#SBATCH --account=m4259_g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=64
#SBATCH --job-name=extract_latents
#SBATCH --output=logs/extract_latents_%j.out
#SBATCH --error=logs/extract_latents_%j.err
#
# Extract frozen OASIS latents + AMOC streamfunction series for linear probing.
#
# 2 GPUs are requested for HOST RAM, not compute: NERSC's shared GPU queue fixes
# 32 cores/GPU at DefMemPerCPU=1796 MB, so 1 GPU caps the job at ~56 GiB, which
# the ZeRO checkpoint reconstruction plus the multi-year zarr open already fills.
# See the eval-OOM lessons in CLAUDE.md.
#
# Usage: sbatch run_extract_oasis_latents.sh <ckpt> <tag> <stride> <years...>

REPO=/pscratch/sd/g/gzhao27/OFM
cd "$REPO"

set +u
source /pscratch/sd/g/gzhao27/anaconda3/etc/profile.d/conda.sh
conda activate /pscratch/sd/g/gzhao27/conda/OFM_train_gpu_zarr3
set -u

export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128,expandable_segments:True"

CKPT=${1:?checkpoint dir}
TAG=${2:?tag}
STRIDE=${3:-5}
shift 3
YEARS="$@"

# Measured 2026-09-05: ~30 s/sample on one rank (loader-bound; the 5.5 s figure is
# the 4-rank TRAINING throughput and does not apply). A 3-year stride-5 run (218
# samples) TIMEOUT'd at ~150/218 and, because the psi series is only written at the
# end, lost everything. Run ONE YEAR PER JOB (~73 samples, ~40 min) with a per-year
# OUT_DIR, e.g.  sbatch --export=ALL,OUT_DIR=".../latents/y2017" ... 2017
echo "extract latents — job $SLURM_JOB_ID | $CKPT $TAG | stride $STRIDE | years $YEARS | out ${OUT_DIR:-default}"

python scripts/extract_oasis_latents.py \
    --checkpoint "$CKPT" --tag "$TAG" \
    --stride "$STRIDE" --years $YEARS \
    --residual --depth-indices config --save-encoder \
    --out-dir "${OUT_DIR:-Agent Report/Experiment data/latents}"
