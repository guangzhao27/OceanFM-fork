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
aurora test: /pscratch/sd/g/gzhao27/OFM/test/aurora_model_check.ipynb

# TODO:
1. to speed up the glory dataloader, I wrote a implementation.md file. 
To test the run time of dataloader, the path is /pscratch/sd/g/gzhao27/OFM/notebooks/glorys_dataloader_test.ipynb

1. Use claude generated dataloader for Glory, need to check the code and put the dummy mask and correct mask in the correct position. need to check if it works in salloc. 
  a. the commands: 
  mkdir -p /pscratch/sd/g/gzhao27/glorys_data
python data_processing/generate_glorys_dummy_stats_and_masks.py \
    --glorys_root /global/cfs/cdirs/m4259/GLORYS/GLOBAL_MULTIYEAR_PHY_001_030/cmems_mod_glo_phy_my_0.083deg_P1D-m_202311 \
    --output_dir  /pscratch/sd/g/gzhao27/glorys_data \
    --n_samples 30 --coarsen_factor 12

  sbatch scripts/NERSC/run_glorys_train.sh S 5e-4 20 aurora-glorys null glorys_run_01
3. in data processing combine 2d vaiables to .nc files, autocheck if the variable included in the combined.nc
4. aurora not support bf16, need a wrapper function, context: /pscratch/sd/g/gzhao27/OFM/src/train/aurora_train.py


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



