#!/bin/bash

cd /sdcc/u/gzhao/scratch/OFM/OceanFM
source ~/.bashrc
conda activate /sdcc/u/gzhao/scratch/conda/OFM

model_stage_list=("XS" "S" "M")
model_stage_list=("S")  # For testing purposes, limit to S
lr_list=("7e-4" "5e-4" "3e-4")
lr_list=("5e-4")  # For testing purposes, limit to 3e-4
N_list=("4" "9" "14")
N_list=("14")  # For testing purposes, limit to N=14
project_name="ofm_lr_search"
project_name="ofm_omip_3d_only"  # For testing purposes
resume_checkpoint_path="/sdcc/u/gzhao/scratch/OFM/OceanFM/checkpoints/wmb_20260121_101444_S_5e-4_14_320568"
# Loop through all combinations
for model_stage in "${model_stage_list[@]}"; do
    for lr in "${lr_list[@]}"; do
        for N in "${N_list[@]}"; do
            echo "Submitting job: model=$model_stage, lr=$lr, N=$N"
            sbatch scripts/IC2/run_deepspeed_parallel_IC2.sh $model_stage $lr $N $project_name $resume_checkpoint_path
            sleep 1  # Small delay to avoid overwhelming the scheduler
        done
    done
done

echo "All jobs submitted!"