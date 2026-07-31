#!/bin/bash
#SBATCH -p csi
#SBATCH -t 1-00:00:00
#SBATCH --account=csiml
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --qos=csi
#SBATCH --gres=gpu:4
#SBATCH --nodelist=amphost[003-004]

set -u
set -o pipefail

PROJECT_ROOT="/hpcgpfs01/scratch/nmaheshwa/OceanFM"
cd "$PROJECT_ROOT" || exit 1

source ~/.bashrc
conda activate OFM

# ============================================================
# Scaling-study configuration
# ============================================================

# model_stage_list=("M")
model_stage_list=("M")

lr="5e-4"
N=14
epochs=20

project_name="ofm_model_size_scaling"
resume_checkpoint_path=null

mail_user="nmaheshwa@bnl.gov"
poll_seconds=60

LOG_DIR="./logs/model_size_scaling"
MANIFEST="$LOG_DIR/scaling_runs.csv"

mkdir -p "$LOG_DIR"

if [[ ! -f "$MANIFEST" ]]; then
    echo "job_id,run_name,stage,lr,n_files,state,slurm_log,wandb_path" \
        > "$MANIFEST"
fi

find_wandb_path() {
    local slurm_log="$1"

    grep "Log Path:" "$slurm_log" 2>/dev/null |
        head -1 |
        sed 's/.*Log Path: //g' |
        sed 's|/files/*$||'
}

job_succeeded() {
    local job_id="$1"
    local slurm_log="$2"
    local state

    state=$(
        sacct -n -X -j "$job_id" \
            --format=State \
            | head -1 \
            | xargs
    )

    [[ "$state" == COMPLETED* ]] &&
        grep -q "Training completed" "$slurm_log"
}

for model_stage in "${model_stage_list[@]}"; do
    echo
    echo "=================================================="
    echo "Submitting scaling run: stage=$model_stage"
    echo "=================================================="

    timestamp=$(date +%Y%m%d_%H%M%S)
    run_name="scaling_${timestamp}_${model_stage}_lr${lr}_N${N}"

    submission=$(
        sbatch \
            --mail-user="$mail_user" \
            --mail-type=END,FAIL \
            /hpcgpfs01/scratch/nmaheshwa/OceanFM/scripts/IC2/run_deepspeed_parallel_IC2.sh \
            "$model_stage" \
            "$lr" \
            "$N" \
            "$project_name" \
            "$resume_checkpoint_path" \
            "$epochs" \
            "$run_name" \
    )

    job_id=$(echo "$submission" | awk '/Submitted batch job/{print $NF}')

    if [[ -z "$job_id" ]]; then
        echo "Could not extract a job ID from:"
        echo "$submission"
        exit 1
    fi

    echo "Submitted job $job_id"
    echo "Run name: $run_name"

    while squeue -h -j "$job_id" | grep -q .; do
        state=$(
            squeue -h -j "$job_id" -o "%T" |
                head -1
        )
        elapsed=$(
            squeue -h -j "$job_id" -o "%M" |
                head -1
        )

        echo "$(date): job=$job_id stage=$model_stage state=$state elapsed=$elapsed"
        sleep "$poll_seconds"
    done

    # Allow Slurm and W&B output to flush.
    sleep 10

    slurm_log="$PROJECT_ROOT/slurm-${job_id}.out"

    if [[ ! -f "$slurm_log" ]]; then
        echo "Missing Slurm log: $slurm_log"
        echo "$job_id,$run_name,$model_stage,$lr,$N,MISSING_LOG,$slurm_log," \
            >> "$MANIFEST"
        exit 1
    fi

    cp "$slurm_log" "$LOG_DIR/${run_name}_${job_id}.log"

    wandb_path=$(find_wandb_path "$slurm_log")

    if [[ -n "$wandb_path" && -d "$wandb_path" ]]; then
        echo "Syncing W&B run: $wandb_path"
        wandb sync "$wandb_path" || \
            echo "Warning: W&B sync failed for $wandb_path"
    else
        echo "Warning: W&B path was not found for job $job_id"
    fi

    state=$(
        sacct -n -X -j "$job_id" \
            --format=State \
            | head -1 \
            | xargs
    )

    echo "$job_id,$run_name,$model_stage,$lr,$N,$state,$slurm_log,$wandb_path" \
        >> "$MANIFEST"

    if job_succeeded "$job_id" "$slurm_log"; then
        echo "Stage $model_stage completed successfully."
    else
        echo "Stage $model_stage failed or did not complete."
        echo "Inspect: $slurm_log"
        exit 1
    fi
done

echo
echo "=================================================="
echo "Scaling study completed"
echo "Manifest: $MANIFEST"
echo "=================================================="