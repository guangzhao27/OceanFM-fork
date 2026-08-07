#!/bin/bash
#SBATCH --job-name=wind-head-ft
#SBATCH -p csi
#SBATCH --account=csiml
#SBATCH --qos=csi
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=2:00:00
#SBATCH --output=wind_head_finetune_%j.out
#SBATCH --error=wind_head_finetune_%j.err

set -euo pipefail

module load python/3.12-anaconda-2024.10
eval "$(conda shell.bash hook)"
conda deactivate
conda activate /sdcc/u/mmorrison/.conda/envs/OFM


repo_root=${OCEANFM_REPO_ROOT:-/hpcgpfs01/scratch/mmorrison/OceanFM-fork}
cd "$repo_root"

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Repo: $repo_root"

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}

srun python -u /hpcgpfs01/scratch/mmorrison/OceanFM-fork/scripts/IC2/eval_umap.py 