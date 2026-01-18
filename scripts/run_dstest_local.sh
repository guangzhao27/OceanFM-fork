#!/bin/bash
cd /pscratch/sd/g/gzhao27/OFM
source ~/anaconda3/etc/profile.d/conda.sh
conda activate OFM

# PyTorch memory optimization
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128,expandable_segments:True"

# get number of GPUs and nodes from slurm
NUM_GPUS=$SLURM_GPUS_PER_NODE
NUM_NODES=$SLURM_NNODES

echo "========================================"
echo "DeepSpeed Multi-GPU Training"
echo "========================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPUs: $NUM_GPUS"
echo "Nodes: $NUM_NODES"
echo "Config: configs/deepspeed_config.yaml"
echo "========================================"

N=1
BASE="/global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files_with_wind"
TRAIN_LIST=$BASE/train_file_list.txt
TEST_LIST=$BASE/test_file_list.txt
TRAIN_FILES=$(head -n $N $TRAIN_LIST | \
  sed "s|^|\"$BASE/|" | sed 's|$|"|' | \
  paste -sd, -)
TEST_FILES=$(sed "s|^|\"$BASE/|" $TEST_LIST | sed 's|$|"|' | paste -sd, -)

# Run local launcher
deepspeed scripts/ds_multi_file_train.py \
    xarray.external_stats_path="/global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files_with_wind/averaged_summary_statistics.nc" \
    xarray.ocean_mask_2d_path="/global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files_with_wind/2d_land_mask.nc" \
    xarray.ocean_mask_3d_path="/global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files_with_wind/3d_land_mask.nc" \
    "xarray.data_paths=[$TRAIN_FILES]" \
    "xarray.heldout_test_path=[$TEST_FILES]" \
    training.batch_size=4 \
    aurora_model.stage=XS \
    training.epochs=1

# python scripts/ds_multi_file_train.py \
#     xarray.external_stats_path="/global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files_with_wind/averaged_summary_statistics.nc" \
#     xarray.ocean_mask_2d_path="/global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files_with_wind/2d_land_mask.nc" \
#     xarray.ocean_mask_3d_path="/global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files_with_wind/3d_land_mask.nc" \
#     'xarray.data_paths=["/global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files_with_wind/Omon_CanESM5_omip1_r1i1p2f1_180x360_170001-200912.zarr","/global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files_with_wind/Omon_CAS-ESM2-0_omip1_r1i1p1f1_180x360_000101-037212.zarr"]' \
#     training.batch_size=1 \
#     aurora_model.stage=XS \
#     training.epochs=10

# python scripts/ds_multi_file_train.py \
#   xarray.history=2 \
#   xarray.ocean_mask_2d_path="/global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files_with_wind/2d_land_mask.nc" \
#   xarray.ocean_mask_3d_path="/global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files_with_wind/3d_land_mask.nc" \
#   'xarray.data_paths=["/global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files_with_wind/Omon_CanESM5_omip1_r1i1p2f1_180x360_170001-200912.zarr","/global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files_with_wind/Omon_CAS-ESM2-0_omip1_r1i1p1f1_180x360_000101-037212.zarr"]' \
#   training.batch_size=1 \
#   aurora_model.stage=S \
#   training.epochs=10


echo "========================================"
echo "Training completed"
echo "========================================"
