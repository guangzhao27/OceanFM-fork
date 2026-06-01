# OceanFM
The first Ocean Foundation Model with CMIP6

![Ocean Foundation Model Logo](https://github.com/SciDAC-ImPACTS/OceanFM/blob/main/ofm.png)

## use screen
screen -ls

- build 
screen -S job_monitor

- reattach
screen -d -r job_monitor
screen -r job_monitor 

- quit
screen -X -S job_monitor quit

## IC2
conda activate /sdcc/u/gzhao/scratch/conda/OFM
local run: /sdcc/u/gzhao/scratch/OFM/OceanFM/scripts/IC2/test_jobs_local_salloc.sh
multiple node sbatch training: /sdcc/u/gzhao/scratch/OFM/OceanFM/scripts/IC2/submit_jobs.sh

batch Parameters: surf_vars, static_vars, atmos_vars, metadata

test on auto-regressive performance:
  bash /sdcc/u/gzhao/scratch/OFM/OceanFM/scripts/IC2/run_eval_multistep_rmse.sh <ROLLOUT_STRIDE> <MAX_SAMPLES>

# DeepSpeed Command

Single GPU run: python scirpts/ds_toy_train.py

Single node run: deepspeed scripts/ds_toy_train.py
Multiple node run: 

```srun --ntasks=$NUM_NODES \
     --ntasks-per-node=1 \
     torchrun \
         --nnodes=$NUM_NODES \
         --nproc_per_node=4 \
         --rdzv_backend=c10d \
         --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
         scripts/ds_multi_file_train.py
```

their loaded datasets are matched per iteration

Deepspeed parallel training:    
`srun deepspeed train.py`    
or check `./scripts/run_deepspeed_parallel.sh`

command ends all deepspeed processes in NERSC     
`pkill -u $USER -f deepspeed`

The data directory: `/global/cfs/cdirs/m4259/OFM/OMIP_new`

# Generate Zarr Data
toy run required data:
zarr data_list: 
combined_ncar_cesm2_omip2_Omon_gr_v20190802_006201-012212.zarr
combined_ncar_cesm2_omip2_Omon_gr_v20190802_006201-012212_2.zarr
mask_2d_path
mask_3d_path
external_stats_path

# Test files
notebook test: /pscratch/sd/g/gzhao27/OFM/notebooks

# 202601, running data detail
/pscratch/sd/g/gzhao27/OFM/data_processing/data_processing_readme.txt 

# TODO:
3. in data processing combine 2d vaiables to .nc files, autocheck if the variable included in the combined.nc
4. aurora not support bf16, need a wrapper function, context: /pscratch/sd/g/gzhao27/OFM/src/train/aurora_train.py



# Error of regridding:

## mismatch:

[1/6] Checking file existence...
  ✓ so: /global/cfs/cdirs/m4259/OFM/OMIP_new/so/so_Omon_CNRM-CM6-1_omip1_r1i1p1f2_180x360_170001-200812.nc
  ✓ thetao: /global/cfs/cdirs/m4259/OFM/OMIP_new/thetao/thetao_Omon_CNRM-CM6-1_omip1_r1i1p1f2_180x360_170001-200812.nc
  ✓ combined_nc: /global/cfs/cdirs/m4259/OFM/OMIP_new/combined/Omon_CNRM-CM6-1_omip1_r1i1p1f2_180x360_170001-200812.nc
  ✓ zarr: /global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files/Omon_CNRM-CM6-1_omip1_r1i1p1f2_180x360_170001-200812.zarr

[2/6] Opening files (lazy loading)...
  ✓ All files opened successfully
    SO dims: {'lat': 180, 'lon': 360, 'nbnd': 2, 'depth': 37, 'time': 4268, 'axis_nbounds': 2}
    THETAO dims: {'lat': 180, 'lon': 360, 'nbnd': 2, 'depth': 37, 'time': 3968, 'axis_nbounds': 2}
    Combined dims: {'lat': 180, 'lon': 360, 'nbnd': 2, 'depth': 37, 'time': 4268, 'axis_nbounds': 2}
    Zarr dims: {'lat': 180, 'lon': 360, 'depth': 37, 'nbnd': 2, 'time': 4268, 'axis_nbounds': 2}


1/6] Checking file existence...
  ✓ so: /global/cfs/cdirs/m4259/OFM/OMIP_new/so/so_Omon_GFDL-OM4p5B_omip1_r1i1p1f1_180x360_170801-200712.nc
  ✓ thetao: /global/cfs/cdirs/m4259/OFM/OMIP_new/thetao/thetao_Omon_GFDL-OM4p5B_omip1_r1i1p1f1_180x360_170801-200712.nc
  ✓ combined_nc: /global/cfs/cdirs/m4259/OFM/OMIP_new/combined/Omon_GFDL-OM4p5B_omip1_r1i1p1f1_180x360_170801-200712.nc
  ✓ zarr: /global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files/Omon_GFDL-OM4p5B_omip1_r1i1p1f1_180x360_170801-200712.zarr

[2/6] Opening files (lazy loading)...
  ✓ All files opened successfully
    SO dims: {'lat': 180, 'lon': 360, 'nbnd': 2, 'depth': 37, 'time': 3120, 'bnds': 2}
    THETAO dims: {'lat': 180, 'lon': 360, 'nbnd': 2, 'depth': 37, 'time': 3600, 'bnds': 2}
    Combined dims: {'lat': 180, 'lon': 360, 'nbnd': 2, 'depth': 37, 'time': 3600, 'bnds': 2}
    Zarr dims: {'lat': 180, 'lon': 360, 'depth': 37, 'nbnd': 2, 'time': 3600, 'bnds': 2}



[11/30] Processing pair:
  SO file: so_Omon_CNRM-CM6-1-HR_omip2_r1i1p1f2_180x360_166001-201812.nc
  THETAO file: thetao_Omon_CNRM-CM6-1-HR_omip2_r1i1p1f2_180x360_166001-201812.nc
  Output: Omon_CNRM-CM6-1-HR_omip2_r1i1p1f2_180x360_166001-201812.nc
  ⚠ WARNING: Corresponding thetao file not found, skipping...

[12/30] Processing pair:
  SO file: so_Omon_CNRM-CM6-1_omip1_r1i1p1f2_180x360_170001-200812.nc
  THETAO file: thetao_Omon_CNRM-CM6-1_omip1_r1i1p1f2_180x360_170001-200812.nc
  Output: Omon_CNRM-CM6-1_omip1_r1i1p1f2_180x360_170001-200812.nc
  ⚠ WARNING: Corresponding thetao file not found, skipping...


  SO file: so_Omon_GFDL-OM4p5B_omip1_r1i1p1f1_180x360_170801-200712.nc
  THETAO file: thetao_Omon_GFDL-OM4p5B_omip1_r1i1p1f1_180x360_170801-200712.nc
  Output: Omon_GFDL-OM4p5B_omip1_r1i1p1f1_180x360_170801-200712.nc

  [6/30] Processing pair:
  SO file: so_Omon_CESM2_omip1_r2i1p1f1_180x360_000101-037212.nc
  THETAO file: thetao_Omon_CESM2_omip1_r2i1p1f1_180x360_000101-037212.nc
  Output: Omon_CESM2_omip1_r2i1p1f1_180x360_000101-037212.nc
  ⚠ WARNING: Corresponding thetao file not found, skipping...
## 


46336117 runs with original 
srun --ntasks=8 --ntasks-per-node=4 \
bash -c "torchrun \
  --nnodes=8 \
  --nproc_per_node=4 \
  --rdzv_backend=c10d \
  --rdzv_endpoint=$MASTER_ADDR:29500 \
  scripts/ds_toy_train.py"


  changed file /pscratch/sd/g/gzhao27/conda/OFM/lib/python3.10/site-packages/aurora/batch.py for bf16 training


multi file data loader works, run test_train_val_loader
OFM run local multi file with toy data works
OFM run local multi file with zarr serious one, not work yet, port problem


TOFINISH:
2. save ds engine for every 1000 steps, also the best performance model
1. verify the performance validate every 1000 steps, not just epochs. 
3. set the random seed, so the sampling is the same to continue training
3. record different metrics, include the spectrum one
2. automatically submit jobs for N = 4, 9, 14
3. validate and test should use deepspeed too




test models with ds_engine instead of single model 
During training (all ranks):


to finish:
check how we reduce multiple gpu into single value
flops profiler, this is tricky, record the flops of forward or backward??
continue training
Data loading is actually a bottle-neck now

continue training didn't save optimizer state



