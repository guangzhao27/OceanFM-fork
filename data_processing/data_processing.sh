#!/bin/bash


# Read arguments
datapath="$1"
varname="$2"
filename="$3"
output_path="$4"

# datapath="/global/cfs/projectdirs/m4931/gsharing/css03_data/CMIP6/OMIP/NCC/NorESM2-LM/omip2/r1i1p1f1/Omon/thetao/gr/v20190920/thetao_Omon_NorESM2-LM_omip2_r1i1p1f1_gr_175001-175912.nc"
# varname='thetao'
# output_path="/global/cfs/cdirs/m4259/OFM/OMIP/regrid"

if [ -z "$datapath" ] || [ -z "$varname" ]; then
    echo "Usage: $0 <datapath> <varname>"
    exit 1
fi

if [ -f "$datapath" ]; then
    echo "Processing $datapath ..."

    # Step 1: Run data preprocessing
    python OFM_dataprocessing.py --path "$datapath" --output "$output_path/temp/src_SCRIP_${filename}.nc"

    # Step 2: Generate target grid
    ncremap -g "$output_path/temp/tgt_SCRIP_${filename}.nc" -G latlon=180,360


    # Step 3: Define depth levels
    levels_surf=($(seq 5 10 155))  # (start step stop)
    levels_deep=(175 205 250 300 375 450 550 700 850 1000 1250 1500 1750 2000 2300 2600 3000 3500 4000 4500 5300)
    levels=("${levels_surf[@]}" "${levels_deep[@]}")
    levels_str=$(IFS=, ; echo "${levels[*]}")
    nlevels=$(echo "$levels_str" | awk -F',' '{print NF}')

    ncap2 -O -v -s "defdim(\"depth\",$nlevels);depth[\$depth]={$levels_str};" "$output_path/temp/tgt_vertical_${filename}.nc"

     # Step 4: Create mapping file
    ncremap -a bilin \
        -s "$output_path/temp/src_SCRIP_${filename}.nc" \
        -g "$output_path/temp/tgt_SCRIP_${filename}.nc" \
        -m "$output_path/temp/map_${filename}.nc"

    # Step 5: Trim unnecessary variables
    ncks -O -C -x -v vertices_latitude,vertices_longitude \
        $datapath \
        "$output_path/temp/src_data_${filename}_trimmed.nc" 

    # Step 6: Remap with vertical dimension
    ncremap --preserve=mean \
        -v "$varname" \
        -m "$output_path/temp/map_${filename}.nc" \
        --vrt_out="$output_path/temp/tgt_vertical_${filename}.nc" \
        -R '--rgr lat_dmn_nm=lat --rgr lon_dmn_nm=lon --rgr lat_nm_out=lat --rgr lon_nm_out=lon' \
        "$output_path/temp/src_data_${filename}_trimmed.nc" \
        "$output_path/temp/src_data_${filename}_remapped.nc"

    echo "Remapping complete. Output: ${output_path}/regrid/${filename}_remapped.nc"
else
    echo "Error: file not found - $datapath"
    exit 1
fi