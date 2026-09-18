#!/bin/bash

cd /pscratch/sd/g/gzhao27/OFM
source /pscratch/sd/g/gzhao27/anaconda3/etc/profile.d/conda.sh
conda activate OFM

#========================================
# Configuration
#========================================
model_stage_list=("S")
lr_list=("5e-4")
N_list=("14")

project_name="ofm_omip_3d_only"
CHECKPOINT_DIR="./checkpoints"  # Directory where DeepSpeed checkpoints are saved
MAX_RESUBMIT_ATTEMPTS=5         # Max number of times to resubmit if training doesn't complete
LOG_DIR="./logs"                # Directory to store job logs and status

resume_checkpoint_path=null
epochs=20 # epochs should continue past the checkpoint saved number of steps

#========================================
# Helper Functions
#========================================

# Function to find the latest checkpoint
find_latest_checkpoint() {
    local stage=$1
    local lr=$2
    local n=$3

    local latest_ckpt=$(find "$CHECKPOINT_DIR" -maxdepth 1 -type d -name "nersc_*_${stage}_${lr}_${n}_*" | sort -V | tail -1)

    if [ -n "$latest_ckpt" ]; then
        echo "$latest_ckpt"
    else
        echo "null"
    fi
}

# Function to check if job completed successfully
check_job_completion() {
    local slurm_log=$1

    if [ ! -f "$slurm_log" ]; then
        return 1  # Job hasn't started yet
    fi

    if grep -q "Training completed" "$slurm_log"; then
        return 0  # Successfully completed
    fi

    if grep -q "RuntimeError\|CUDA error\|Out of memory" "$slurm_log"; then
        return 1  # Failed with error
    fi

    if grep -q "Test metrics:\|Held-out Test metrics:" "$slurm_log"; then
        return 0  # Successfully completed
    fi

    return 1  # Unknown status
}

# Function to sync wandb offline logs
sync_wandb_logs() {
    local slurm_log=$1

    echo "Syncing W&B offline logs..."

    if [ ! -f "$slurm_log" ]; then
        echo "  SLURM log not found, skipping W&B sync"
        return 1
    fi

    local wandb_path=$(grep "Log Path:" "$slurm_log" | head -1 | sed 's/.*Log Path: //g' | sed 's|/files||g')

    if [ -z "$wandb_path" ]; then
        echo "  No W&B log path found in job log, skipping W&B sync"
        return 1
    fi

    echo "  Found W&B run: $wandb_path"

    if [ -d "$wandb_path" ]; then
        echo "  Syncing: $wandb_path"
        wandb sync "$wandb_path" 2>&1 | grep -E "Synced|already synced|ERROR" || true
        echo "  W&B sync complete"
        return 0
    else
        echo "  W&B directory not found: $wandb_path"
        return 1
    fi
}

# Function to submit job and track it
submit_and_monitor_job() {
    local model_stage=$1
    local lr=$2
    local n=$3
    local attempt=$4

    echo "=========================================="
    echo "Submitting job: model=$model_stage, lr=$lr, N=$n (Attempt $attempt/$MAX_RESUBMIT_ATTEMPTS)"
    echo "=========================================="

    local run_name="nersc_$(date +%Y%m%d_%H%M%S)_${model_stage}_${lr}_${n}_attempt_${attempt}"
    echo "Run name: $run_name"

    local current_resume_checkpoint="$resume_checkpoint_path"
    if [ "$attempt" -gt 1 ]; then
        current_resume_checkpoint=$(find_latest_checkpoint "$model_stage" "$lr" "$n")
        if [ "$current_resume_checkpoint" != "null" ]; then
            echo "Found checkpoint: $current_resume_checkpoint"
        else
            echo "No checkpoint found, starting from scratch"
        fi
    fi

    local job_output=$(sbatch scripts/NERSC/run_deepspeed_parallel.sh \
        $model_stage $lr $n $project_name "$current_resume_checkpoint" $epochs "$run_name")

    local job_id=$(echo "$job_output" | grep -oP 'Submitted batch job \K\d+')
    echo "Job ID: $job_id submitted"

    echo "Waiting for job $job_id to complete..."
    squeue -j $job_id > /dev/null 2>&1
    while [ $? -eq 0 ]; do
        sleep 30
        squeue -j $job_id > /dev/null 2>&1
    done

    echo "Job $job_id finished. Checking completion status..."
    sleep 5

    local slurm_log=$(find . -maxdepth 1 -name "slurm-${job_id}.out" | head -1)

    if [ -z "$slurm_log" ]; then
        slurm_log=$(ls -t slurm-*.out 2>/dev/null | head -1)
    fi

    if [ -f "$slurm_log" ]; then
        cp "$slurm_log" "$LOG_DIR/${run_name}_attempt_${attempt}.log"
        echo "Log saved to: $LOG_DIR/${run_name}_attempt_${attempt}.log"
    fi

    echo ""
    sync_wandb_logs "$slurm_log"
    echo ""

    if check_job_completion "$slurm_log"; then
        echo "✓ Job completed successfully!"
        return 0
    else
        echo "✗ Job did not complete training. Will resubmit if attempts remain."
        return 1
    fi
}

#========================================
# Main Loop
#========================================

mkdir -p "$LOG_DIR"

echo "Starting job submission with auto-retry..."
echo "Max resubmit attempts: $MAX_RESUBMIT_ATTEMPTS"
echo ""

for model_stage in "${model_stage_list[@]}"; do
    for lr in "${lr_list[@]}"; do
        for N in "${N_list[@]}"; do
            attempt=1
            success=false

            while [ $attempt -le $MAX_RESUBMIT_ATTEMPTS ] && [ "$success" = false ]; do
                if submit_and_monitor_job "$model_stage" "$lr" "$N" "$attempt"; then
                    success=true
                    echo "SUCCESS: Training completed for model=$model_stage, lr=$lr, N=$N"
                else
                    if [ $attempt -lt $MAX_RESUBMIT_ATTEMPTS ]; then
                        echo "RESUBMITTING: Training incomplete. Attempt $((attempt+1))/$MAX_RESUBMIT_ATTEMPTS"
                        sleep 5
                    else
                        echo "FAILED: Max retry attempts reached for model=$model_stage, lr=$lr, N=$N"
                    fi
                fi
                attempt=$((attempt + 1))
            done

            echo ""
            sleep 2
        done
    done
done

echo "=========================================="
echo "All jobs processed!"
echo "Check logs in: $LOG_DIR"
echo "=========================================="

# Example setting:
# model_stage_list=("XS" "S" "M")
# lr_list=("7e-4" "5e-4" "3e-4")
# N_list=("4" "9" "14")
# project_name="ofm_lr_search"
# resume_checkpoint_path=null  or "/pscratch/sd/g/gzhao27/OFM/checkpoints/nersc_20260304_232056_S_5e-4_14_attempt_1"
# CHECKPOINT_DIR="./checkpoints"
# MAX_RESUBMIT_ATTEMPTS=3
