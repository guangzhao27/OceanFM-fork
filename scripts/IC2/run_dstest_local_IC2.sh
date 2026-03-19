# salloc --account=csiml -p csi -q csi --gres=gpu:2  --cpus-per-task=1 -t 01:00:00 -n 2

cd /sdcc/u/gzhao/scratch/OFM/OceanFM
source ~/.bashrc
conda activate /sdcc/u/gzhao/scratch/conda/OFM

# PyTorch memory optimization
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128,expandable_segments:True"

# Set Triton cache to avoid NFS issues
export TRITON_CACHE_DIR="/sdcc/u/gzhao/scratch/.triton"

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

RUN_NAME="wmb_$(date +%Y%m%d_%H%M%S)_$(hostname)_${SLURM_JOB_ID:-nojid}"
echo "Run name: $RUN_NAME"
N=2
BASE="/sdcc/u/gzhao/scratch/OFM/zarr_files_with_wind"
TRAIN_LIST=$BASE/train_file_list.txt
TEST_LIST=$BASE/test_file_list.txt
TRAIN_FILES=$(head -n $N $TRAIN_LIST | \
  sed "s|^|\"$BASE/|" | sed 's|$|"|' | \
  paste -sd, -)
TEST_FILES=$(sed "s|^|\"$BASE/|" $TEST_LIST | sed 's|$|"|' | paste -sd, -)
echo TEST_FILES: $TEST_FILES
wandb offline
# Run local launcher
deepspeed scripts/ds_multi_file_train.py \
    xarray.external_stats_path="$BASE/averaged_summary_statistics.nc" \
    xarray.ocean_mask_2d_path="$BASE/2d_land_mask.nc" \
    xarray.ocean_mask_3d_path="$BASE/3d_land_mask.nc" \
    "xarray.data_paths=[$TRAIN_FILES]" \
    "xarray.heldout_test_path=[$TEST_FILES]" \
    training.batch_size=1 \
    xarray.train_frac=0.01 \
    xarray.val_frac=0.01 \
    aurora_model.stage=XXXS \
    training.epochs=1 \
    training.val_every=20 \
    training.log_every=1 \
    wandb.run_name=$RUN_NAME \
    wandb.enabled=false \
    xarray.normalise_inputs=true \
    xarray.normalise_targets=false \
    training.sampling_rate=0.2 \
    training.resume_checkpoint_path=null \
    xarray.exclude_vars_from_loss=["sosstsst","sosstsst","sosstsst","sosstsst"] \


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
