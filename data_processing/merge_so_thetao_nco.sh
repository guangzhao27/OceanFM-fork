#!/bin/bash
#
# Alternative script using NCO (NetCDF Operators) for memory-efficient merging
# This is much faster and uses less memory than the Python approach
#
# Input directories: 
#   - /global/cfs/cdirs/m4259/OFM/OMIP_new/so/
#   - /global/cfs/cdirs/m4259/OFM/OMIP_new/thetao/

source ~/anaconda3/etc/profile.d/conda.sh
conda activate OFM

# Set directories
SO_DIR="/global/cfs/cdirs/m4259/OFM/OMIP_new/so"
THETAO_DIR="/global/cfs/cdirs/m4259/OFM/OMIP_new/thetao"
OUTPUT_DIR="/global/cfs/cdirs/m4259/OFM/OMIP_new/combined"
ZARR_DIR="/global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files"

# Create output directories if they don't exist
mkdir -p "$OUTPUT_DIR"
mkdir -p "$ZARR_DIR"

# Log file
LOG_FILE="$OUTPUT_DIR/merge_nco_log_$(date +%Y%m%d_%H%M%S).txt"

echo "Starting so-thetao merge using NCO at $(date)" | tee "$LOG_FILE"
echo "SO directory: $SO_DIR" | tee -a "$LOG_FILE"
echo "THETAO directory: $THETAO_DIR" | tee -a "$LOG_FILE"
echo "Output directory: $OUTPUT_DIR" | tee -a "$LOG_FILE"
echo "Zarr output directory: $ZARR_DIR" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"

# Counter for tracking progress
total_files=$(ls -1 "$SO_DIR"/so_*.nc 2>/dev/null | wc -l)
current_file=0
successful=0
failed=0
skipped=0

# Start overall timer
overall_start=$(date +%s)

# Loop through all so_*.nc files
for so_file in "$SO_DIR"/so_*.nc; do
    # Check if file exists
    if [ ! -f "$so_file" ]; then
        echo "No so_*.nc files found in $SO_DIR" | tee -a "$LOG_FILE"
        exit 1
    fi
    
    # Extract filename without path
    so_filename=$(basename "$so_file")
    
    # Generate corresponding thetao filename
    thetao_filename="${so_filename/so_/thetao_}"
    thetao_file="$THETAO_DIR/$thetao_filename"
    
    # Extract the common part for output filename
    output_filename=$(echo "$so_filename" | sed 's/^so_//')
    output_file="$OUTPUT_DIR/$output_filename"
    
    # Increment counter
    current_file=$((current_file + 1))
    
    echo "" | tee -a "$LOG_FILE"
    echo "[$current_file/$total_files] Processing pair:" | tee -a "$LOG_FILE"
    echo "  SO file: $so_filename" | tee -a "$LOG_FILE"
    echo "  THETAO file: $thetao_filename" | tee -a "$LOG_FILE"
    echo "  Output: $output_filename" | tee -a "$LOG_FILE"
    
    # Check if thetao file exists
    if [ ! -f "$thetao_file" ]; then
        echo "  ⚠ WARNING: Corresponding thetao file not found, skipping..." | tee -a "$LOG_FILE"
        skipped=$((skipped + 1))
        continue
    fi
    
    # Check if output file already exists
    if [ -f "$output_file" ]; then
        echo "  ⚠ WARNING: Output NetCDF file already exists, skipping merge..." | tee -a "$LOG_FILE"
        echo "  → Checking if Zarr conversion is needed..." | tee -a "$LOG_FILE"
        skipped=$((skipped + 1))
        
        # Skip to zarr conversion (don't continue, go to zarr section)
        skip_merge=true
    else
        skip_merge=false
    fi
    
    # Merge using NCO - this is MUCH more memory efficient
    if [ "$skip_merge" = false ]; then
        file_start=$(date +%s)
        echo "  → Merging with NCO (ncks)..." | tee -a "$LOG_FILE"
        
        # Step 1: Copy the so file to output
        echo "    Copying SO file as base..." | tee -a "$LOG_FILE"
        cp "$so_file" "$output_file"
        
        if [ $? -ne 0 ]; then
            echo "  ✗ ERROR: Failed to copy SO file" | tee -a "$LOG_FILE"
            failed=$((failed + 1))
            rm -f "$output_file"
            continue
        fi
        
        # Step 2: Append thetao variable from thetao file
        echo "    Appending thetao variable..." | tee -a "$LOG_FILE"
        ncks -A -v thetao "$thetao_file" "$output_file" 2>&1 | tee -a "$LOG_FILE"
        
        if [ ${PIPESTATUS[0]} -ne 0 ]; then
            echo "  ✗ Merge failed" | tee -a "$LOG_FILE"
            failed=$((failed + 1))
            rm -f "$output_file"
            echo "----------------------------------------" | tee -a "$LOG_FILE"
            continue
        fi
        
        file_end=$(date +%s)
        file_elapsed=$((file_end - file_start))
        
        # Get output file size
        file_size=$(stat -c%s "$output_file" 2>/dev/null || stat -f%z "$output_file" 2>/dev/null)
        file_size_gb=$(echo "scale=2; $file_size / 1024 / 1024 / 1024" | bc)
        
        echo "  ✓ Merge completed successfully (${file_elapsed}s, ${file_size_gb}GB)" | tee -a "$LOG_FILE"
        successful=$((successful + 1))
    fi
    
    # Step 3: Convert to Zarr format (regardless of whether merge happened)
    if [ -f "$output_file" ]; then
        echo "  → Converting to Zarr format..." | tee -a "$LOG_FILE"
        zarr_start=$(date +%s)
        
        # Generate zarr directory name (remove .nc extension)
        zarr_name="${output_filename%.nc}.zarr"
        zarr_path="$ZARR_DIR/$zarr_name"
        
        # Check if zarr already exists
        if [ -d "$zarr_path" ]; then
            echo "    ⚠ Zarr already exists, skipping conversion..." | tee -a "$LOG_FILE"
        else
            # Convert using external Python script
            python3 /pscratch/sd/g/gzhao27/OFM/data_processing/convert_nc_to_zarr.py \
                "$output_file" "$zarr_path" 2>&1 | sed 's/^/    /' | tee -a "$LOG_FILE"
            
            zarr_exit=${PIPESTATUS[0]}
            zarr_end=$(date +%s)
            zarr_elapsed=$((zarr_end - zarr_start))
            
            if [ $zarr_exit -eq 0 ]; then
                # Get zarr directory size
                zarr_size=$(du -sb "$zarr_path" 2>/dev/null | cut -f1)
                zarr_size_gb=$(echo "scale=2; $zarr_size / 1024 / 1024 / 1024" | bc)
                echo "    ✓ Zarr created (${zarr_elapsed}s, ${zarr_size_gb}GB)" | tee -a "$LOG_FILE"
            else
                echo "    ✗ Zarr conversion failed after ${zarr_elapsed}s" | tee -a "$LOG_FILE"
            fi
        fi
    fi
    
    echo "----------------------------------------" | tee -a "$LOG_FILE"
done

# Calculate overall elapsed time
overall_end=$(date +%s)
overall_elapsed=$((overall_end - overall_start))
hours=$((overall_elapsed / 3600))
minutes=$(((overall_elapsed % 3600) / 60))
seconds=$((overall_elapsed % 60))

echo "" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"
echo "Merge process complete at $(date)" | tee -a "$LOG_FILE"
echo "Total files processed: $total_files" | tee -a "$LOG_FILE"
echo "  Successful: $successful" | tee -a "$LOG_FILE"
echo "  Failed: $failed" | tee -a "$LOG_FILE"
echo "  Skipped: $skipped" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"
echo "TIMING SUMMARY:" | tee -a "$LOG_FILE"
echo "  Total elapsed time: ${overall_elapsed}s (${hours}h ${minutes}m ${seconds}s)" | tee -a "$LOG_FILE"
if [ $successful -gt 0 ]; then
    avg_time=$((overall_elapsed / successful))
    echo "  Average time per file: ${avg_time}s" | tee -a "$LOG_FILE"
fi
echo "========================================" | tee -a "$LOG_FILE"
echo "Log file saved to: $LOG_FILE" | tee -a "$LOG_FILE"
