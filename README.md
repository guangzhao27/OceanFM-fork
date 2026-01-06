# OceanFM
The first Ocean Foundation Model with CMIP6

![Ocean Foundation Model Logo](https://github.com/SciDAC-ImPACTS/OceanFM/blob/main/ofm.png)

# DeepSpeed Command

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


# TODO:
1. Test the build_train_val_test_dataloaders function
1. automatically switch among different model size within the config
2. solve the kelvin data in thetao, include thetao_Omon_ACCESS-OM2_omip2_r1i1p1f1_180x360_000101-036612_kelvin
thetao_Omon_ACCESS-OM2-025_omip2_r1i1p1f1_180x360_000101-036612
3. in data processing combine 2d vaiables to .nc files, autocheck if the variable included in the combined.nc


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