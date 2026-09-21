#!/bin/bash
#SBATCH --qos=regular
#SBATCH --time=24:00:00
#SBATCH --constraint=gpu
#SBATCH --account=m4259_g
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=2
#SBATCH --mem=0
#SBATCH --signal=B:USR1@300
#SBATCH --job-name=oasis_era5_glorys
#SBATCH --output=logs/oasis_era5_glorys_%j.out
#SBATCH --error=logs/oasis_era5_glorys_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=gzhao@bnl.gov

# ---------------------------------------------------------------------------
# OASIS on ERA5+GLORYS (26-depth) — production training with UNATTENDED RELAY.
#
# Trains the in-repo OASIS model on the native-res ERA5+GLORYS grid, reproducing
# the proven d26 infra (2 nodes x 2 GPU = 4 ranks, patch 40, 26 depth, bf16,
# activation checkpointing, 8-thread zarr reads) but with:
#   * OASIS model + a 3D ocean-mask static var (scripts/ds_oasis_era5_glorys_train.py)
#   * DeepSpeed WarmupCosineLR (cosine over COSINE_HORIZON_EPOCHS, run `epochs`)
#   * dense validation curve (VAL_EVERY on a VAL_SAMPLING_RATE subset) in W&B
#
# SELF-RESUBMIT RELAY (no babysitting):
#   The python job writes a DONE sentinel only on clean completion of its epoch
#   loop. This wrapper runs srun in the background and `wait`s on it. On a
#   walltime SIGUSR1 (300 s before the limit) OR when srun exits without DONE, it
#   resubmits itself (RESUBMIT_COUNT+1) resuming from the newest checkpoint —
#   until DONE appears or MAX_RESUBMITS is hit. Because DeepSpeed repoints its
#   `latest` file to `best_model` after every best save, we rewrite `latest` to
#   the newest global_step tag before each relay resume.
#
# Positional args:
#   1 model_stage (S)  2 lr (5e-4)  3 epochs=ACTUAL run length (2)
#   4 project (oasis-era5-glorys)  5 resume_path (null)  6 run_name  7 patch (40)
#   8.. extra Hydra overrides
#
# Env knobs (override via --export=ALL,VAR=...):
#   VAL_EVERY=250  LOG_EVERY=50  SAMPLING_RATE=1.0  VAL_SAMPLING_RATE=0.1
#   COSINE_HORIZON_EPOCHS=6  MAX_RESUBMITS=5  RESUBMIT_COUNT=0 (internal)
#
# Smoke test (debug QOS, 1-2 steps — DO NOT skip before burning GPU-hours):
#   sbatch --qos=debug --time=00:30:00 \
#     --export=ALL,VAL_EVERY=3,LOG_EVERY=1,SAMPLING_RATE=0.02,VAL_SAMPLING_RATE=0.05,MAX_RESUBMITS=0 \
#     scripts/NERSC/run_oasis_era5_glorys_train.sh S 5e-4 1 oasis-era5-glorys null oasis_smoke 40 \
#     'xarray.train_years=[1993]' 'xarray.val_years=[2017]' 'xarray.test_years=[2020]'
#
# Production:
#   sbatch scripts/NERSC/run_oasis_era5_glorys_train.sh S 5e-4 2 oasis-era5-glorys null oasis_d26_S_run01 40
# ---------------------------------------------------------------------------

set -uo pipefail

# Code location. Overridable so a run can be pinned to a specific checkout
# (e.g. a branch under test) without editing this file:
#   sbatch --export=ALL,OFM_REPO=/path/to/checkout scripts/NERSC/run_oasis_era5_glorys_train.sh ...
# The relay resubmits with --export=ALL, so every hop stays on the same code.
# NB checkpoints and logs are resolved relative to REPO, so point OFM_REPO at a
# DURABLE checkout -- not at a scratch copy that may be deleted mid-run.
REPO="${OFM_REPO:-/pscratch/sd/g/gzhao27/OFM}"
SCRIPT_PATH="${REPO}/scripts/NERSC/run_oasis_era5_glorys_train.sh"
cd "$REPO"

# --- conda (disable nounset around conda hooks) ---
set +u
source /pscratch/sd/g/gzhao27/anaconda3/etc/profile.d/conda.sh
conda activate /pscratch/sd/g/gzhao27/conda/OFM_train_gpu_zarr3
set -u

model_stage=${1:-S}
lr=${2:-5e-4}
epochs=${3:-2}
project_name=${4:-oasis-era5-glorys}
resume_checkpoint_path=${5:-null}
run_name=${6:-oasis_d26_S_run01}
patch_size=${7:-40}
EXTRA_OVERRIDES=("${@:8}")

VAL_EVERY=${VAL_EVERY:-250}
LOG_EVERY=${LOG_EVERY:-50}
SAMPLING_RATE=${SAMPLING_RATE:-1.0}
VAL_SAMPLING_RATE=${VAL_SAMPLING_RATE:-0.1}
COSINE_HORIZON_EPOCHS=${COSINE_HORIZON_EPOCHS:-6}
MAX_RESUBMITS=${MAX_RESUBMITS:-5}
RESUBMIT_COUNT=${RESUBMIT_COUNT:-0}

CKPT_DIR="${REPO}/checkpoints/${run_name}"
DONE_FILE="${CKPT_DIR}/DONE"

# Already finished on a prior hop? Stop the relay.
if [ -f "$DONE_FILE" ]; then
    echo "[relay] DONE sentinel already present ($DONE_FILE) — nothing to do."
    exit 0
fi

# --- Resolve the resume argument -------------------------------------------
# First hop uses the caller's resume arg (usually null). Relay hops resume from
# the newest global_step checkpoint; rewrite DeepSpeed's `latest` to that tag
# first (best_model may have clobbered it).
RESUME_ARG="$resume_checkpoint_path"
if [ "$RESUBMIT_COUNT" -gt 0 ] && [ -d "$CKPT_DIR" ]; then
    latest_step=$(ls -d "${CKPT_DIR}"/global_step* 2>/dev/null \
                   | sed 's#.*/global_step##' | sort -n | tail -1)
    if [ -n "${latest_step:-}" ]; then
        echo "global_step${latest_step}" > "${CKPT_DIR}/latest"
        RESUME_ARG="$CKPT_DIR"
        echo "[relay] hop ${RESUBMIT_COUNT}: resuming from global_step${latest_step}"
    else
        echo "[relay][WARN] hop ${RESUBMIT_COUNT} but no global_step* checkpoint found; starting fresh."
    fi
fi

export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128,expandable_segments:True"
export TRITON_CACHE_DIR="/pscratch/sd/g/gzhao27/.triton"
# DeepSpeedCPUAdam / CUDA-op build toolchain (kept for parity; harmless if unused)
export CC=/opt/cray/pe/gcc-native/14/bin/gcc
export CXX=/opt/cray/pe/gcc-native/14/bin/g++
export CUDA_HOME=/opt/nvidia/hpc_sdk/Linux_x86_64/25.5/cuda/12.9
export LIBRARY_PATH=/opt/nvidia/hpc_sdk/Linux_x86_64/24.5/math_libs/12.4/targets/x86_64-linux/lib:${LIBRARY_PATH:-}

NUM_GPUS=$SLURM_GPUS_PER_NODE
NUM_NODES=$SLURM_NNODES
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_NODELIST" | head -n 1)
export MASTER_PORT=29506

echo "========================================"
echo "OASIS + ERA5+GLORYS (26-depth) — job $SLURM_JOB_ID  (relay hop ${RESUBMIT_COUNT}/${MAX_RESUBMITS})"
echo "Nodes     : $SLURM_NODELIST"
echo "Geometry  : ${NUM_GPUS} GPU/node x ${NUM_NODES} nodes = $((NUM_GPUS * NUM_NODES)) ranks"
echo "Stage     : $model_stage   patch: $patch_size   lr: $lr"
echo "epochs    : $epochs   cosine_horizon: ${COSINE_HORIZON_EPOCHS}"
echo "val_every : $VAL_EVERY  val_sampling: $VAL_SAMPLING_RATE  log_every: $LOG_EVERY"
echo "run_name  : $run_name   resume: $RESUME_ARG"
echo "MASTER    : $MASTER_ADDR:$MASTER_PORT"
echo "========================================"

wandb offline || true

# --- Relay resubmission (idempotent) ---------------------------------------
RESUBMITTED=0
resubmit_if_needed() {
    if [ "$RESUBMITTED" -ne 0 ]; then return; fi
    if [ -f "$DONE_FILE" ]; then
        echo "[relay] DONE present — training complete, not resubmitting."
        return
    fi
    if [ "$RESUBMIT_COUNT" -ge "$MAX_RESUBMITS" ]; then
        echo "[relay][STOP] MAX_RESUBMITS=${MAX_RESUBMITS} reached without DONE. Giving up."
        return
    fi
    local next=$((RESUBMIT_COUNT + 1))
    echo "[relay] resubmitting hop ${next} (resume from newest checkpoint)…"
    sbatch --export=ALL,OFM_REPO=${REPO},RESUBMIT_COUNT=${next},VAL_EVERY=${VAL_EVERY},LOG_EVERY=${LOG_EVERY},SAMPLING_RATE=${SAMPLING_RATE},VAL_SAMPLING_RATE=${VAL_SAMPLING_RATE},COSINE_HORIZON_EPOCHS=${COSINE_HORIZON_EPOCHS},MAX_RESUBMITS=${MAX_RESUBMITS} \
        "$SCRIPT_PATH" "$model_stage" "$lr" "$epochs" "$project_name" null "$run_name" "$patch_size" "${EXTRA_OVERRIDES[@]}"
    RESUBMITTED=1
}

on_timeout() {
    echo "[relay] SIGUSR1 (walltime approaching) — checkpoint is saved every ${VAL_EVERY} steps; relaying."
    resubmit_if_needed
    # Stop the training step cleanly, then exit so the new job can take over.
    kill -TERM "${SRUN_PID:-0}" 2>/dev/null || true
    wait "${SRUN_PID:-0}" 2>/dev/null || true
    exit 0
}
trap on_timeout USR1

srun --ntasks="$NUM_NODES" \
     --ntasks-per-node=1 \
     torchrun \
         --nnodes="$NUM_NODES" \
         --nproc_per_node="$NUM_GPUS" \
         --rdzv_backend=c10d \
         --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
         scripts/ds_oasis_era5_glorys_train.py \
            aurora_model.stage=$model_stage \
            model_stages.${model_stage}.patch_size=$patch_size \
            training.batch_size=4 \
            training.lr=$lr \
            training.epochs=$epochs \
            training.cosine_horizon_epochs=$COSINE_HORIZON_EPOCHS \
            training.val_every=$VAL_EVERY \
            training.val_sampling_rate=$VAL_SAMPLING_RATE \
            training.log_every=$LOG_EVERY \
            training.use_bf16=true \
            training.activation_checkpointing=true \
            training.num_workers=0 \
            training.resume_checkpoint_path=$RESUME_ARG \
            training.sampling_rate=$SAMPLING_RATE \
            wandb.run_name=$run_name \
            wandb.project=$project_name \
            "${EXTRA_OVERRIDES[@]}" &
SRUN_PID=$!
wait "$SRUN_PID"
train_exit_code=$?

echo "[relay] srun exited with code ${train_exit_code}."
if [ -f "$DONE_FILE" ]; then
    echo "========================================"
    echo "Training COMPLETE (DONE sentinel present). Relay finished."
    echo "========================================"
    exit 0
fi

# srun ended without DONE (crash or pre-walltime exit) and USR1 didn't fire.
resubmit_if_needed
exit $train_exit_code
