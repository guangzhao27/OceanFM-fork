#!/usr/bin/env python3
"""
OFM-dataprocessing.py
=====================
Generate a source SCRIP grid file from a NetCDF dataset using pyremap.

Usage:
    python OFM-dataprocessing.py --path /path/to/input.nc --output /path/to/output_SCRIP.nc
"""

import argparse
import numpy as np
import xarray as xr
import pyremap
import os
import sys


def detect_lat_lon_names(ds):
    """Identify latitude and longitude variable names in the dataset."""
    coords = list(ds.coords)
    if 'longitude' in coords and 'latitude' in coords:
        return 'latitude', 'longitude'
    elif 'lon' in coords and 'lat' in coords:
        return 'lat', 'lon'
    elif 'nav_lat' in coords and 'nav_lon' in coords:
        return 'nav_lat', 'nav_lon'
    else:
        raise KeyError(f"Cannot find recognizable coordinate names in dataset. Found coords: {coords}")


def mask_invalid_coordinates(ds, lat_name, lon_name):
    """Apply masking if valid_min / valid_max attributes exist."""
    for var_name in [lat_name, lon_name]:
        for bound, func in zip(['min', 'max'], ['greater', 'less']):
            attr = f'valid_{bound}'
            if attr in ds[var_name].attrs:
                limit = ds[var_name].attrs[attr]
                condition = getattr(np, f'{func}_equal')(ds[var_name], limit)
                ds[var_name] = ds[var_name].where(condition)
    return ds


def main():
    parser = argparse.ArgumentParser(description="Generate source SCRIP grid file using pyremap.")
    parser.add_argument("--path", type=str, required=True, help="Path to input NetCDF dataset.")
    parser.add_argument("--output", type=str, required=True, help="Output path for SCRIP file.")
    args = parser.parse_args()

    data_path = args.path
    output_path = args.output

    if not os.path.exists(data_path):
        print(f"Error: Input file not found at {data_path}", file=sys.stderr)
        sys.exit(1)

    ds = xr.open_dataset(data_path, decode_times=False)

    # Identify coordinate names
    try:
        latVarName, lonVarName = detect_lat_lon_names(ds)
    except KeyError as e:
        print(e, file=sys.stderr)
        sys.exit(1)

    # Apply coordinate masking
    ds = mask_invalid_coordinates(ds, latVarName, lonVarName)

    # Choose appropriate grid descriptor
    if ds[lonVarName].ndim > 1 and ds[latVarName].ndim > 1:
        descriptorClass = 'LatLon2DGridDescriptor'
    else:
        descriptorClass = 'LatLonGridDescriptor'

    descriptor = getattr(pyremap, descriptorClass).read(
        ds=ds, lat_var_name=latVarName, lon_var_name=lonVarName
    )

    # Write SCRIP grid file
    descriptor.to_scrip(output_path)

    print(f"SCRIP file generation complete. {output_path}")


if __name__ == "__main__":
    main()