#!/bin/bash

# Usage: ./submit_job.sh
# Submits multiple jobs with different GPU counts: 1, 2, 4, 8, 16, 32, 64, 128

# Define GPU counts to test
GPU_COUNTS=(16 )

# Max GPUs per node
MAX_GPUS_PER_NODE=4

echo "========================================"
echo "Submitting jobs for GPU scaling test"
echo "GPU counts: ${GPU_COUNTS[@]}"
echo "========================================"

# Loop through each GPU count
for TOTAL_GPUS in "${GPU_COUNTS[@]}"; do
    
    # Calculate nodes and GPUs per node
    if [ "$TOTAL_GPUS" -le "$MAX_GPUS_PER_NODE" ]; then
        NUM_NODES=1
        GPUS_PER_NODE=$TOTAL_GPUS
    else
        # Calculate number of nodes needed
        NUM_NODES=$(( (TOTAL_GPUS + MAX_GPUS_PER_NODE - 1) / MAX_GPUS_PER_NODE ))
        GPUS_PER_NODE=$MAX_GPUS_PER_NODE
    fi
    
    # Calculate actual total GPUs (in case it's not evenly divisible)
    ACTUAL_GPUS=$((NUM_NODES * GPUS_PER_NODE))
    
    echo ""
    echo "Submitting job ${TOTAL_GPUS} GPUs:"
    echo "  Nodes: $NUM_NODES"
    echo "  GPUs per node: $GPUS_PER_NODE"
    echo "  Actual total GPUs: $ACTUAL_GPUS"
    echo "  Output file: slurm-gpu${TOTAL_GPUS}.out"
    
    # Submit the job with the specified configuration
    sbatch --nodes=$NUM_NODES \
           --gpus-per-node=$GPUS_PER_NODE \
           --ntasks-per-node=$GPUS_PER_NODE \
           --output="slurm-gpu${TOTAL_GPUS}.out" \
           scripts/run_deepspeed_parallel.sh
    
    # Small delay between submissions
    sleep 1
done

echo ""
echo "========================================"
echo "All jobs submitted successfully!"
echo "========================================"
