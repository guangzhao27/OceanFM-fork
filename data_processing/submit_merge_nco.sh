#!/bin/bash
#SBATCH --job-name=merge_nco
#SBATCH --output=/global/cfs/cdirs/m4259/OFM/OMIP_new/combined/slurm_nco-%j.out
#SBATCH --error=/global/cfs/cdirs/m4259/OFM/OMIP_new/combined/slurm_nco-%j.err
#SBATCH --qos=regular
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --constraint=cpu
#SBATCH --account=m4259

# Description:
# SLURM batch script to merge so and thetao NetCDF files using NCO
# NCO is much more memory-efficient than Python xarray for large files


echo "=========================================="
echo "SLURM Job Information"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURM_NODELIST"
echo "Started at: $(date)"
echo "=========================================="

# Activate conda environment (if needed)
# NCO should be available in the base conda environment

# Show NCO version
echo "NCO version:"
ncks --version 2>&1 | head -1

echo "=========================================="

# Navigate to working directory
cd /pscratch/sd/g/gzhao27/OFM/data_processing

# Run the merge script
bash merge_so_thetao_nco.sh

echo "=========================================="
echo "Job completed at: $(date)"
echo "=========================================="
