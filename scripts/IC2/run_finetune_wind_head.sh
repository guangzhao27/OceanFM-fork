#!/bin/bash
#SBATCH --job-name=wind-head-ft
#SBATCH -p csi
#SBATCH --account=csiml
#SBATCH --qos=csi
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=wind_head_finetune_%j.out
#SBATCH --error=wind_head_finetune_%j.err

set -euo pipefail

module load python/3.12-anaconda-2024.10
eval "$(conda shell.bash hook)"
conda deactivate
conda activate /sdcc/u/mmorrison/.conda/envs/OFM


model_stage=${1:-M}
lr=${2:-5e-4}
epochs=${3:-40}
pretrained_checkpoint_path=${4:-"/hpcgpfs01/scratch/mmorrison/OceanFM-fork/checkpoints/experiment_1/best_model"}
run_name=${5:-wind_head_finetune}
repo_root=${OCEANFM_REPO_ROOT:-/hpcgpfs01/scratch/mmorrison/OceanFM-fork}
cd "$repo_root"

echo "Starting wind-head finetuning at $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Repo: $repo_root"
echo "Stage: $model_stage"
echo "LR: $lr"
echo "Epochs: $epochs"
echo "Pretrained checkpoint: $pretrained_checkpoint_path"
echo "Run name: $run_name"

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export TRITON_CACHE_DIR="/hpcgpfs01/scratch/mmorrison/.triton"
mkdir -p "$TRITON_CACHE_DIR"

wandb offline

BASE="/hpcgpfs01/scratch/gzhao/OMIP-zarr"
TRAIN_LIST="$BASE/train_file_list.txt"

N_FILES=${N_FILES:-14}

TRAIN_FILES=$(
    head -n "$N_FILES" "$TRAIN_LIST" |
    sed "s|^|\"$BASE/|" |
    sed 's|$|"|' |
    paste -sd, -
)

echo "Using $N_FILES OMIP training files"
echo "$TRAIN_FILES"

srun python -u scripts/IC2/train_finetune_large.py \
  aurora_model.stage="$model_stage" \
  training.lr="$lr" \
  training.epochs="$epochs" \
  +training.pretrained_checkpoint_path="$pretrained_checkpoint_path" \
  training.batch_size="${BATCH_SIZE:-4}" \
  training.num_workers="${NUM_WORKERS:-8}" \
  training.sampling_rate="${SAMPLING_RATE:-1.0}" \
  training.use_bf16="${USE_BF16:-true}" \
  training.save_checkpoint_path="/hpcgpfs01/scratch/mmorrison/checkpoints" \
  xarray.external_stats_path="$BASE/averaged_summary_statistics.nc" \
  xarray.ocean_mask_2d_path="$BASE/2d_land_mask.nc" \
  xarray.ocean_mask_3d_path="$BASE/3d_land_mask.nc" \
  "xarray.data_paths=[$TRAIN_FILES]" \
  wandb.run_name="$run_name" \
  wandb.project="${WANDB_PROJECT:-oceanfm-wind-head-finetune-M}"

echo "Finished wind-head finetuning at $(date)"