#!/bin/bash
#
# Add UAS and VAS wind variables to combined files using optimized approach
# Avoids _FillValue attribute issues by not copying problematic attributes

source ~/anaconda3/etc/profile.d/conda.sh
conda activate OFM

# Set directories
COMBINED_DIR="/global/cfs/cdirs/m4259/OFM/OMIP_new/combined"
UAS_DIR="/global/cfs/cdirs/m4259/OFM/OMIP_new/uas"
VAS_DIR="/global/cfs/cdirs/m4259/OFM/OMIP_new/vas"
OUTPUT_DIR="/global/cfs/cdirs/m4259/OFM/OMIP_new/combined_with_wind"
ZARR_DIR="/global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files_with_wind"

# Create output directories if they don't exist
mkdir -p "$OUTPUT_DIR"
mkdir -p "$ZARR_DIR"

# Log file
LOG_FILE="$OUTPUT_DIR/add_wind_nco_log_$(date +%Y%m%d_%H%M%S).txt"

echo "Starting wind variable addition using NCO at $(date)" | tee "$LOG_FILE"
echo "Combined directory: $COMBINED_DIR" | tee -a "$LOG_FILE"
echo "Output directory: $OUTPUT_DIR" | tee -a "$LOG_FILE"
echo "Zarr output directory: $ZARR_DIR" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"

# Counter for tracking progress
combined_files=($(find "$COMBINED_DIR" -maxdepth 1 -name "Omon_*.nc" -type f | sort))
total_files=${#combined_files[@]}
current_file=0
successful=0
failed=0
skipped=0

if [ $total_files -eq 0 ]; then
    echo "ERROR: No Omon_*.nc files found in $COMBINED_DIR" | tee -a "$LOG_FILE"
    exit 1
fi

# Start overall timer
overall_start=$(date +%s)

# Function to determine OMIP version
get_wind_files() {
    local combined_filename=$1
    
    if [[ "$combined_filename" == *"omip1"* ]]; then
        UAS_FILE="$UAS_DIR/uas_Omon_NCEP_omip1_180x360_194801-200912.nc"
        VAS_FILE="$VAS_DIR/vas_Omon_NCEP_omip1_180x360_194801-200912.nc"
    elif [[ "$combined_filename" == *"omip2"* ]]; then
        UAS_FILE="$UAS_DIR/uas_Omon_JRAv13_omip2_180x360_195801-201812.nc"
        VAS_FILE="$VAS_DIR/vas_Omon_JRAv13_omip2_180x360_195801-201812.nc"
    else
        return 1
    fi
    return 0
}

# Helper Python script to duplicate wind data without FillValue issues
create_duplicated_wind() {
    local input_file=$1
    local output_file=$2
    local var_name=$3
    local multiplier=$4
    
    python3 << EOF
import netCDF4 as nc4
import numpy as np

input_file = "$input_file"
output_file = "$output_file"
var_name = "$var_name"
multiplier = $multiplier

try:
    ds_in = nc4.Dataset(input_file, 'r')
    ds_out = nc4.Dataset(output_file, 'w', format='NETCDF4_CLASSIC')
    
    # Create dimensions
    for dimname in ds_in.dimensions:
        if dimname == 'time':
            ds_out.createDimension(dimname, ds_in.dimensions[dimname].size * multiplier)
        else:
            ds_out.createDimension(dimname, ds_in.dimensions[dimname].size)
    
    # Create variable WITHOUT _FillValue attribute
    var_in = ds_in.variables[var_name]
    var_out = ds_out.createVariable(var_name, var_in.datatype, ('time', 'lat', 'lon'), zlib=False)
    
    # Copy safe attributes only (skip _FillValue)
    for attr_name in var_in.ncattrs():
        if '_Fill' not in attr_name and 'fill' not in attr_name.lower():
            try:
                var_out.setncattr(attr_name, var_in.getncattr(attr_name))
            except:
                pass
    
    # Load and duplicate data
    data = var_in[:]
    duplicated = np.tile(data, (multiplier, 1, 1))
    var_out[:] = duplicated
    
    ds_in.close()
    ds_out.close()
    print("OK")
except Exception as e:
    print(f"ERROR: {e}", file=__import__('sys').stderr)
    __import__('sys').exit(1)
EOF
}

# Loop through all combined files
for combined_file in "${combined_files[@]}"; do
    if [ ! -f "$combined_file" ]; then
        continue
    fi
    
    combined_filename=$(basename "$combined_file")
    output_file="$OUTPUT_DIR/${combined_filename%.nc}_with_wind.nc"
    
    current_file=$((current_file + 1))
    
    echo "" | tee -a "$LOG_FILE"
    echo "[$current_file/$total_files] Processing: $combined_filename" | tee -a "$LOG_FILE"
    
    # Get corresponding UAS and VAS files
    if ! get_wind_files "$combined_filename"; then
        echo "  ✗ ERROR: Could not determine OMIP version" | tee -a "$LOG_FILE"
        failed=$((failed + 1))
        echo "----------------------------------------" | tee -a "$LOG_FILE"
        continue
    fi
    
    # Check if wind files exist
    if [ ! -f "$UAS_FILE" ] || [ ! -f "$VAS_FILE" ]; then
        echo "  ✗ ERROR: Wind files not found" | tee -a "$LOG_FILE"
        failed=$((failed + 1))
        echo "----------------------------------------" | tee -a "$LOG_FILE"
        continue
    fi
    
    # Check if output file already exists
    if [ -f "$output_file" ]; then
        echo "  ⚠ WARNING: Output file already exists, skipping..." | tee -a "$LOG_FILE"
        skipped=$((skipped + 1))
        echo "----------------------------------------" | tee -a "$LOG_FILE"
        continue
    fi
    
    # Get time dimensions
    time_result=$(python3 /pscratch/sd/g/gzhao27/OFM/data_processing/get_time_dims.py "$combined_file" "$UAS_FILE" 2>&1)
    
    if [[ "$time_result" == "ERROR" ]] || [ -z "$time_result" ]; then
        echo "  ✗ ERROR: Could not read time dimensions" | tee -a "$LOG_FILE"
        failed=$((failed + 1))
        echo "----------------------------------------" | tee -a "$LOG_FILE"
        continue
    fi
    
    combined_time=$(echo "$time_result" | awk '{print $1}')
    uas_time=$(echo "$time_result" | awk '{print $2}')
    
    echo "  Combined time: $combined_time, UAS time: $uas_time" | tee -a "$LOG_FILE"
    
    if (( combined_time % uas_time != 0 )); then
        echo "  ✗ ERROR: Combined time not a multiple of UAS time" | tee -a "$LOG_FILE"
        failed=$((failed + 1))
        echo "----------------------------------------" | tee -a "$LOG_FILE"
        continue
    fi
    
    time_multiplier=$((combined_time / uas_time))
    echo "  Time multiplier: ${time_multiplier}x" | tee -a "$LOG_FILE"
    
    file_start=$(date +%s)
    
    # Step 1: Copy combined file
    echo "  → Copying combined file..." | tee -a "$LOG_FILE"
    cp "$combined_file" "$output_file"
    
    if [ $? -ne 0 ]; then
        echo "  ✗ ERROR: Failed to copy combined file" | tee -a "$LOG_FILE"
        failed=$((failed + 1))
        rm -f "$output_file"
        echo "----------------------------------------" | tee -a "$LOG_FILE"
        continue
    fi
    
    # Step 2: Create and append UAS
    echo "  → Adding UAS variable..." | tee -a "$LOG_FILE"
    temp_uas="/tmp/uas_dup_$$.nc"
    
    create_duplicated_wind "$UAS_FILE" "$temp_uas" "uas" "$time_multiplier" 2>&1 | grep -v "^$" | sed 's/^/    /' | tee -a "$LOG_FILE"
    
    if [ $? -ne 0 ]; then
        echo "  ✗ ERROR: Failed to create UAS" | tee -a "$LOG_FILE"
        failed=$((failed + 1))
        rm -f "$output_file" "$temp_uas"
        echo "----------------------------------------" | tee -a "$LOG_FILE"
        continue
    fi
    
    ncks -A "$temp_uas" "$output_file" 2>&1 | grep -E "ERROR|error" | sed 's/^/    /' | tee -a "$LOG_FILE"
    ncks_exit=$?
    rm -f "$temp_uas"
    
    if [ $ncks_exit -ne 0 ]; then
        echo "  ✗ ERROR: Failed to append UAS" | tee -a "$LOG_FILE"
        failed=$((failed + 1))
        rm -f "$output_file"
        echo "----------------------------------------" | tee -a "$LOG_FILE"
        continue
    fi
    
    # Step 3: Create and append VAS
    echo "  → Adding VAS variable..." | tee -a "$LOG_FILE"
    temp_vas="/tmp/vas_dup_$$.nc"
    
    create_duplicated_wind "$VAS_FILE" "$temp_vas" "vas" "$time_multiplier" 2>&1 | grep -v "^$" | sed 's/^/    /' | tee -a "$LOG_FILE"
    
    if [ $? -ne 0 ]; then
        echo "  ✗ ERROR: Failed to create VAS" | tee -a "$LOG_FILE"
        failed=$((failed + 1))
        rm -f "$output_file" "$temp_vas"
        echo "----------------------------------------" | tee -a "$LOG_FILE"
        continue
    fi
    
    ncks -A "$temp_vas" "$output_file" 2>&1 | grep -E "ERROR|error" | sed 's/^/    /' | tee -a "$LOG_FILE"
    ncks_exit=$?
    rm -f "$temp_vas"
    
    if [ $ncks_exit -ne 0 ]; then
        echo "  ✗ ERROR: Failed to append VAS" | tee -a "$LOG_FILE"
        failed=$((failed + 1))
        rm -f "$output_file"
        echo "----------------------------------------" | tee -a "$LOG_FILE"
        continue
    fi
    
    file_end=$(date +%s)
    file_elapsed=$((file_end - file_start))
    file_size_gb=$(echo "scale=2; $(stat -c%s "$output_file") / 1024 / 1024 / 1024" | bc 2>/dev/null)
    
    echo "  ✓ Wind variables added (${file_elapsed}s, ${file_size_gb}GB)" | tee -a "$LOG_FILE"
    successful=$((successful + 1))
    
    # Step 4: Convert to Zarr
    echo "  → Converting to Zarr..." | tee -a "$LOG_FILE"
    zarr_start=$(date +%s)
    zarr_name="${combined_filename%.nc}_with_wind.zarr"
    zarr_path="$ZARR_DIR/$zarr_name"
    
    if [ -d "$zarr_path" ]; then
        echo "    ⚠ Zarr already exists" | tee -a "$LOG_FILE"
    else
        python3 /pscratch/sd/g/gzhao27/OFM/data_processing/convert_nc_to_zarr.py \
            "$output_file" "$zarr_path" 2>&1 | grep -E "success|✓|ERROR|✗" | sed 's/^/    /' | tee -a "$LOG_FILE"
        
        if [ -d "$zarr_path" ]; then
            zarr_end=$(date +%s)
            zarr_elapsed=$((zarr_end - zarr_start))
            zarr_size_gb=$(du -sb "$zarr_path" 2>/dev/null | awk '{print $1}' | xargs -I {} echo "scale=2; {} / 1024 / 1024 / 1024" | bc 2>/dev/null)
            echo "    ✓ Zarr created (${zarr_elapsed}s, ${zarr_size_gb}GB)" | tee -a "$LOG_FILE"
        fi
    fi
    
    echo "----------------------------------------" | tee -a "$LOG_FILE"
done

# Summary
overall_end=$(date +%s)
overall_elapsed=$((overall_end - overall_start))
hours=$((overall_elapsed / 3600))
minutes=$(((overall_elapsed % 3600) / 60))
seconds=$((overall_elapsed % 60))

echo "" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"
echo "Process complete at $(date)" | tee -a "$LOG_FILE"
echo "Total: $total_files | Successful: $successful | Failed: $failed | Skipped: $skipped" | tee -a "$LOG_FILE"
echo "Elapsed time: ${overall_elapsed}s (${hours}h ${minutes}m ${seconds}s)" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"
echo "Log file: $LOG_FILE" | tee -a "$LOG_FILE"
