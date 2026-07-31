# Log

## Agent-Report

### 2026-07-31 16:06
- **Git HEAD:** f39eff0 (dirty — cosine LR scheduler + rewritten `scripts/submit_scaling_study.sh` uncommitted)
- **Script:** scripts/submit_scaling_study.sh -> scripts/ds_multi_file_train.py
- **Data:** /hpcgpfs01/scratch/nmaheshwa/OASIS-zarr (first 2 files of `train_file_list.txt`; stats `oasis_averaged_summary_statistics.nc`, masks in `masks/`)
- **Command:** `STAGES="XXXS" RUN_NAME_PREFIX="lrsmoke" PROJECT_NAME="ofm_lr_smoke" LR=5e-4 N=2 EPOCHS=1 MAX_STEPS=20 VAL_EVERY=1000 LOG_EVERY=1 LR_WARMUP_FRAC=0.25 LR_MIN_RATIO=0.01 NODES=1 GPUS_PER_NODE=2 WALLTIME=00:40:00 RUN_EVAL=false POLL_SECONDS=30 bash scripts/submit_scaling_study.sh`
- **Results:** Cosine LR schedule verified end-to-end through the DeepSpeed path. Header printed `LR schedule: cosine | base_lr=0.0005 | total_steps=20 | warmup_steps=5 | min_lr=5e-06`. Observed LR trace (both ranks agreeing): step1 2.0e-4, step2 3.0e-4, step3 4.0e-4, step4 5.0e-4 (peak), step5 5.0e-4, step6 4.95e-4, step7 4.79e-4, step8 4.53e-4, step9 4.18e-4, step10 3.76e-4, step11 3.29e-4, step12 2.78e-4, step13 2.27e-4, step14 1.76e-4 — matches the closed-form warmup+cosine to 3 s.f. Train loss 1.1228 -> 0.4500 over 14 steps. Job cancelled (`scancel 384449`) at step 14 of 20 once the schedule was confirmed; no checkpoint written (VAL_EVERY=1000 and cancellation before the max_steps save).
- **Notes:** SLURM job 384449, partition csi, 1 node x 2 GPUs (amphost), ~0.5 s/step after warmup. Purpose was to validate the new `training.lr_scheduler` block (`src/train/lr_scheduler.py`) and the rewritten end-to-end driver, not to train. Driver itself worked: generated `logs/model_size_scaling/jobs/lrsmoke_20260731_160623_XXXS_lr5e-4_N2.sbatch`, submitted, polled, and archived the log. Note for later: `xarray.land_mask_*` / `atmosphere_mask_*` overrides passed by the driver are inert — neither trainer forwards them to `build_train_val_test_from_filepaths`.
