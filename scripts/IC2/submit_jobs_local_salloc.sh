#!/bin/bash

cd /sdcc/u/gzhao/scratch/OFM/OceanFM
source ~/.bashrc
conda activate /sdcc/u/gzhao/scratch/conda/OFM


model_stage_list=("XXXS")  # For testing purposes, limit to S
lr_list=("5e-4")  # For testing purposes, limit to 3e-4
N_list=("4")  # For testing purposes, limit to N=14

project_name="test_only"  # For testing purposes
# resume_checkpoint_path="/sdcc/u/gzhao/scratch/OFM/OceanFM/checkpoints/wmb_20260123_135437_S_5e-4_14_321076"
resume_checkpoint_path=null  # For testing purposes, start from scratch
epochs=1 # epochs should continue to passed the checkpoint saved number of steps

# Loop through all combinations
for model_stage in "${model_stage_list[@]}"; do
    for lr in "${lr_list[@]}"; do
        for N in "${N_list[@]}"; do
            echo "Submitting job: model=$model_stage, lr=$lr, N=$N"
            bash scripts/IC2/run_deepspeed_parallel_IC2_local.sh $model_stage $lr $N $project_name $resume_checkpoint_path $epochs
            sleep 1  # Small delay to avoid overwhelming the scheduler
        done
    done
done

echo "All jobs submitted!"


# Example setting:
# model_stage_list=("XXS" "XS" "S" "M")
# lr_list=("7e-4" "5e-4" "3e-4")
# N_list=("4" "9" "14")
# project_name="ofm_lr_search"
# resume_checkpoint_path=null  or "/sdcc/u/gzhao/scratch/OFM/OceanFM/checkpoints/wmb_20260123_135437_S_5e-4_14_321076"