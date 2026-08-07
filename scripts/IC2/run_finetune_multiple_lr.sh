#!/bin/bash
MODEL_STAGE=M
EPOCHS=40
LR=2e-4

CKPTS=(
    
    # "/hpcgpfs01/scratch/mmorrison/OceanFM-fork/checkpoints/experiment_M/global_step100"
    # "/hpcgpfs01/scratch/mmorrison/OceanFM-fork/checkpoints/experiment_M/global_step500"
    # "/hpcgpfs01/scratch/mmorrison/OceanFM-fork/checkpoints/experiment_M/global_step1000"
    # "/hpcgpfs01/scratch/mmorrison/OceanFM-fork/checkpoints/experiment_M/global_step16000"
    # "/hpcgpfs01/scratch/mmorrison/OceanFM-fork/checkpoints/experiment_M/global_step14000"
    "/hpcgpfs01/scratch/mmorrison/OceanFM-fork/checkpoints/experiment_M/global_step12000"
    "/hpcgpfs01/scratch/mmorrison/OceanFM-fork/checkpoints/experiment_M/global_step10000"
    "/hpcgpfs01/scratch/mmorrison/OceanFM-fork/checkpoints/experiment_M/global_step8000"
    "/hpcgpfs01/scratch/mmorrison/OceanFM-fork/checkpoints/experiment_M/global_step6000"
    "/hpcgpfs01/scratch/mmorrison/OceanFM-fork/checkpoints/experiment_M/global_step4000"
    "/hpcgpfs01/scratch/mmorrison/OceanFM-fork/checkpoints/experiment_M/global_step2000"
)

for CKPT in "${CKPTS[@]}"; do
    RUN_NAME="wind_head_ckpt_${CKPT##*/}"

    echo "Submitting ${RUN_NAME}"

    sbatch scripts/IC2/run_finetune_wind_head.sh \
        "$MODEL_STAGE" \
        "$LR" \
        "$EPOCHS" \
        "$CKPT" \
        "$RUN_NAME"
done

# #!/bin/bash

# MODEL_STAGE=S
# EPOCHS=20
# CHECKPOINT="/hpcgpfs01/scratch/mmorrison/OceanFM-fork/checkpoints/experiment_1/best_model"

# LRS=(
#     1e-4
#     2e-4
#     5e-4
#     1e-3
#     2e-3
# )

# previous_job=""

# for LR in "${LRS[@]}"; do
#     RUN_NAME="wind_head_lr${LR}"

#     if [ -z "$previous_job" ]; then
#         previous_job=$(sbatch --parsable \
#             scripts/IC2/run_finetune_wind_head.sh \
#             "$MODEL_STAGE" \
#             "$LR" \
#             "$EPOCHS" \
#             "$CHECKPOINT" \
#             "$RUN_NAME")
#     else
#         previous_job=$(sbatch --parsable \
#             --dependency=afterok:$previous_job \
#             scripts/IC2/run_finetune_wind_head.sh \
#             "$MODEL_STAGE" \
#             "$LR" \
#             "$EPOCHS" \
#             "$CHECKPOINT" \
#             "$RUN_NAME")
#     fi

#     echo "Submitted $RUN_NAME as job $previous_job"
# done

