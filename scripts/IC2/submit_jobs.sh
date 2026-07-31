#!/bin/bash
#!/bin/bash
#SBATCH --account=csiml
#SBATCH --partition=csi
#SBATCH --qos=csi
#SBATCH --job-name=oceanfm_train
#SBATCH --nodes=2
#SBATCH --time=23:00:00
#SBATCH --mail-user=your.email@bnl.gov
#SBATCH --mail-type=BEGIN,END,FAIL

cd /hpcgpfs01/scratch/nmaheshwa/OceanFM 
source ~/.bashrc
conda activate OFM

#========================================
# Configuration
#========================================
model_stage_list=("S")  # For testing purposes, limit to S
lr_list=("5e-4")  # For testing purposes, limit to 3e-4
N_list=("14")  # For testing purposes, limit to N=14

project_name="ofm_omip_oasis_3d_only"  # For testing purposes
CHECKPOINT_DIR="./checkpoints"  # Directory where DeepSpeed checkpoints are saved
#MAX_RESUBMIT_ATTEMPTS=5  # Max number of times to resubmit if training doesn't complete
MAX_RESUBMIT_ATTEMPTS=1  # Max number of times to resubmit if training doesn't complete
LOG_DIR="./logs"  # Directory to store job logs and status

# resume_checkpoint_path="/sdcc/u/gzhao/scratch/OFM/OceanFM/checkpoints/wmb_20260304_232056_S_5e-4_14_attempt_1_no_vos"
resume_checkpoint_path=null 
epochs=20 # epochs should continue to passed the checkpoint saved number of steps

#========================================
# Helper Functions
#========================================

# Function to find the latest checkpoint
find_latest_checkpoint() {
    local stage=$1
    local lr=$2
    local n=$3
    
    # Find the most recent checkpoint directory matching the pattern
    local latest_ckpt=$(find "$CHECKPOINT_DIR" -maxdepth 1 -type d -name "wmb_*_${stage}_${lr}_${n}_*" | sort -V | tail -1)
    
    if [ -n "$latest_ckpt" ]; then
        echo "$latest_ckpt"
    else
        echo "null"
    fi
}

# Function to check if job completed successfully
check_job_completion() {
    local slurm_log=$1
    
    # Check if file exists and contains success markers
    if [ ! -f "$slurm_log" ]; then
        return 1  # Job hasn't started yet
    fi
    
    # Look for training completed message
    if grep -q "Training completed" "$slurm_log"; then
        return 0  # Successfully completed
    fi
    
    # Look for common error messages
    if grep -q "RuntimeError\|CUDA error\|Out of memory" "$slurm_log"; then
        return 1  # Failed with error
    fi
    
    # Check if model was tested (final step in training pipeline)
    if grep -q "Test metrics:\|Held-out Test metrics:" "$slurm_log"; then
        return 0  # Successfully completed
    fi
    
    return 1  # Unknown status
}

# Function to sync wandb offline logs
sync_wandb_logs() {
    local slurm_log=$1
    
    echo "Syncing W&B offline logs..."
    
    # Extract wandb path from SLURM log
    if [ ! -f "$slurm_log" ]; then
        echo "  SLURM log not found, skipping W&B sync"
        return 1
    fi
    
    # Look for "Log Path:" in the log file
    local wandb_path=$(grep "Log Path:" "$slurm_log" | head -1 | sed 's/.*Log Path: //g' | sed 's|/files||g')
    
    if [ -z "$wandb_path" ]; then
        echo "  No W&B log path found in job log, skipping W&B sync"
        return 1
    fi
    
    echo "  Found W&B run: $wandb_path"
    
    # Sync only this specific run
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

# Function to get the latest SLURM log for a job
get_latest_slurm_log() {
    local stage=$1
    local lr=$2
    local n=$3
    
    # Find most recent slurm log file
    ls -t slurm-*.out 2>/dev/null | head -1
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
    
    # Generate run name with timestamp and attempt number
    local run_name="wmb_$(date +%Y%m%d_%H%M%S)_${model_stage}_${lr}_${n}_attempt_${attempt}_no_vos"
    echo "Run name: $run_name"
    
    # Get resume checkpoint from previous run
    local current_resume_checkpoint="$resume_checkpoint_path"
    if [ "$attempt" -gt 1 ]; then
        current_resume_checkpoint=$(find_latest_checkpoint "$model_stage" "$lr" "$n")
        if [ "$current_resume_checkpoint" != "null" ]; then
            echo "Found checkpoint: $current_resume_checkpoint"
        else
            echo "No checkpoint found, starting from scratch"
        fi
    fi
    
    # Submit job and capture job ID
    # local job_output=$(sbatch scripts/IC2/run_deepspeed_parallel_IC2.sh \
    #     $model_stage $lr $n $project_name "$current_resume_checkpoint" $epochs "$run_name")
    local job_output=$(sbatch \
    --mail-user=nmaheshwa@bnl.gov \
    --mail-type=END,FAIL \
    scripts/IC2/run_deepspeed_parallel_IC2.sh \
    "$model_stage" "$lr" "$n" "$project_name" \
    "$current_resume_checkpoint" "$epochs" "$run_name")
    
    local job_id=$(echo "$job_output" | grep -oP 'Submitted batch job \K\d+')
    echo "Job ID: $job_id submitted"
    
    # Wait for job to complete
    echo "Waiting for job $job_id to complete..."
    squeue -j $job_id > /dev/null 2>&1
    while [ $? -eq 0 ]; do
        sleep 30  # Check every 30 seconds
        squeue -j $job_id > /dev/null 2>&1
    done
    
    echo "Job $job_id finished. Checking completion status..."
    
    # Give system a moment to write all logs
    sleep 5
    
    # Find the SLURM log file for this job
    local slurm_log=$(find . -maxdepth 1 -name "slurm-${job_id}.out" | head -1)
    
    if [ -z "$slurm_log" ]; then
        # Try to find recent slurm logs
        slurm_log=$(ls -t slurm-*.out 2>/dev/null | head -1)
    fi
    
    # Copy log to tracking directory with meaningful name
    if [ -f "$slurm_log" ]; then
        cp "$slurm_log" "$LOG_DIR/${run_name}_attempt_${attempt}.log"
        echo "Log saved to: $LOG_DIR/${run_name}_attempt_${attempt}.log"
    fi
    
    # Sync wandb logs regardless of job success or failure
    echo ""
    sync_wandb_logs "$slurm_log"
    echo ""
    
    # Check if completed successfully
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

echo "Starting job submission with auto-retry..."
echo "Max resubmit attempts: $MAX_RESUBMIT_ATTEMPTS"
echo ""

# Loop through all combinations
for model_stage in "${model_stage_list[@]}"; do
    for lr in "${lr_list[@]}"; do
        for N in "${N_list[@]}"; do
            attempt=1
            success=false
            
            # Try submitting and monitoring up to MAX_RESUBMIT_ATTEMPTS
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
            sleep 2  # Small delay between job combinations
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
# resume_checkpoint_path=null  or "/sdcc/u/gzhao/scratch/OFM/OceanFM/checkpoints/wmb_20260123_135437_S_5e-4_14_321076"
# CHECKPOINT_DIR="./checkpoints"  # Where DeepSpeed saves checkpoints
# MAX_RESUBMIT_ATTEMPTS=3  # Auto-resubmit up to 3 times if incomplete
