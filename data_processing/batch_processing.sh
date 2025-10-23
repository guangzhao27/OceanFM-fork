#!/bin/bash

base_path="/global/cfs/projectdirs/m4931/gsharing/css03_data/CMIP6/OMIP"
output_path="/global/cfs/cdirs/m4259/OFM/OMIP"

datapath='/global/cfs/projectdirs/m4931/gsharing/css03_data/CMIP6/OMIP/CNRM-CERFACS/CNRM-CM6-1-HR/omip2/r1i1p1f2/Omon/vo/gn/v20210412/vo_Omon_CNRM-CM6-1-HR_omip2_r1i1p1f2_gn_194401-194512.nc'
varname=$(echo "$datapath" | awk -F'/' '{print $(NF-3)}')
filename=$(basename "$datapath" .nc)

echo "Processing $datapath ..."
bash data_processing.sh "$datapath" "$varname" "$filename" "$output_path"