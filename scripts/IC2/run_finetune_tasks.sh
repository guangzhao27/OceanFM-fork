#!/bin/bash
#SBATCH -p csi
#SBATCH -t 24:00:00
#SBATCH --account csiml
#SBATCH --nodes 1
#SBATCH --ntasks-per-node 1
#SBATCH --qos csi
#SBATCH --gres=gpu:1

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

source /etc/profile.d/conda.sh
conda activate /sdcc/u/gzhao/scratch/conda/OFM

export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128,expandable_segments:True"
export TRITON_CACHE_DIR="/sdcc/u/gzhao/scratch/.triton"

task_list=(
  "nino34_sst"
  "north_america_psl"
  "north_america_precipitation"
)

for task_name in "${task_list[@]}"; do
  case "$task_name" in
    nino34_sst)
      run_name="a_oasis_nino34_sst"
      ;;
    north_america_psl)
      run_name="a_oasis_north_america_psl"
      ;;
    north_america_precipitation)
      run_name="a_oasis_north_america_precipitation"
      ;;
    *)
      echo "Unknown task: $task_name" >&2
      exit 1
      ;;
  esac

  python train.py \
    finetuning.enabled=true \
    finetuning.task="$task_name" \
    wandb.run_name="$run_name"
done