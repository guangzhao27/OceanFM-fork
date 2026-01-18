#!/usr/bin/env python3
"""
Helper script to get time dimensions from NetCDF files.
"""
import sys
import netCDF4 as nc4

if len(sys.argv) != 3:
    print("ERROR", file=sys.stderr)
    sys.exit(1)

try:
    ds_comb = nc4.Dataset(sys.argv[1], 'r')
    ds_uas = nc4.Dataset(sys.argv[2], 'r')
    
    combined_time = ds_comb.dimensions['time'].size
    uas_time = ds_uas.dimensions['time'].size
    
    print(f"{combined_time} {uas_time}")
    
    ds_comb.close()
    ds_uas.close()
except Exception as e:
    print(f"ERROR", file=sys.stderr)
    sys.exit(1)
