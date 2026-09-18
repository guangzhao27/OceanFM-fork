#!/bin/bash

cd /pscratch/sd/g/gzhao27/OFM
source /pscratch/sd/g/gzhao27/anaconda3/etc/profile.d/conda.sh
conda activate OFM


model_stage_list=("XXXS")
lr_list=("5e-4")
N_list=("4")

project_name="test_only"
# resume_checkpoint_path="/pscratch/sd/g/gzhao27/OFM/checkpoints/nersc_20260123_135437_S_5e-4_14_attempt_1"
resume_checkpoint_path=null
epochs=1

# Loop through all combinations
for model_stage in "${model_stage_list[@]}"; do
    for lr in "${lr_list[@]}"; do
        for N in "${N_list[@]}"; do
            echo "Submitting job: model=$model_stage, lr=$lr, N=$N"
            bash scripts/NERSC/run_dstest_local.sh $model_stage $lr $N $project_name $resume_checkpoint_path $epochs
            sleep 1
        done
    done
done

echo "All jobs submitted!"


# Example setting:
# model_stage_list=("XXS" "XS" "S" "M")
# lr_list=("7e-4" "5e-4" "3e-4")
# N_list=("4" "9" "14")
# project_name="ofm_lr_search"
# resume_checkpoint_path=null  or "/pscratch/sd/g/gzhao27/OFM/checkpoints/nersc_20260123_135437_S_5e-4_14_attempt_1"
