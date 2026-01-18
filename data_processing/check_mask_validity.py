#!/usr/bin/env python3
"""
Check if all masked ocean points in data files are non-NaN.

This script validates that all values kept by a 3D mask are valid (non-NaN)
across multiple NetCDF data files in a directory.
"""

import xarray as xr
import numpy as np
import os
from pathlib import Path
import argparse
from typing import Dict, List, Tuple


def load_mask(mask_path: str) -> Tuple[xr.DataArray, str]:
    """
    Load the 3D mask file.
    
    Args:
        mask_path: Path to the mask NetCDF file
        
    Returns:
        Tuple of (mask DataArray, mask variable name)
    """
    print(f"Loading mask from: {mask_path}")
    mask_ds = xr.open_dataset(mask_path, decode_times=False)
    
    # Identify mask variable
    mask_var_name = 'land_mask' if 'land_mask' in mask_ds.data_vars else list(mask_ds.data_vars)[0]
    mask = mask_ds[mask_var_name]
    
    print(f"  Mask variable: {mask_var_name}")
    print(f"  Mask dimensions: {mask.dims}")
    print(f"  Mask shape: {mask.shape}")
    print(f"  Mask unique values: {np.unique(mask.values)}")
    
    # Check if it's a 3D mask
    has_depth = any(dim in mask.dims for dim in ['depth', 'lev', 'z', 'level'])
    print(f"  Is 3D mask (has depth): {has_depth}")
    
    return mask, mask_var_name


def check_file(data_path: str, ocean_mask: xr.DataArray, time_indices: List[int] = None) -> Dict:
    """
    Check if all masked ocean points are non-NaN in a data file.
    
    Args:
        data_path: Path to the NetCDF data file
        ocean_mask: Boolean mask where True = ocean points to validate
        time_indices: List of time indices to check (default: [0, -1])
        
    Returns:
        Dictionary with validation results
    """
    if time_indices is None:
        time_indices = [0, -1]  # Check first and last time steps
    
    results = {
        'file': os.path.basename(data_path),
        'success': True,
        'total_ocean_points': int(ocean_mask.sum().values),
        'time_steps_checked': [],
        'errors': []
    }
    
    try:
        # Detect file type and open accordingly
        is_zarr = data_path.endswith('.zarr') or os.path.isdir(data_path)
        
        if is_zarr:
            # Open zarr file
            ds = xr.open_zarr(data_path)
        else:
            # Open NetCDF file - try with chunking first, fall back to no chunking if dask not available
            try:
                ds = xr.open_dataset(data_path, chunks={'time': 100}, decode_times=False)
            except (ValueError, ImportError) as e:
                # Dask not available or chunk manager issue, load without chunking
                ds = xr.open_dataset(data_path, decode_times=False)
        
        # Find the main data variable (skip coordinate variables)
        data_vars = [v for v in ds.data_vars if len(ds[v].dims) >= 3]
        if not data_vars:
            results['success'] = False
            results['errors'].append("No 3D+ data variables found")
            return results
        
        main_var = data_vars[0]  # Use first 3D+ variable
        print(f"\n  Checking variable: {main_var}")
        print(f"  Shape: {ds[main_var].shape}, Dims: {ds[main_var].dims}")
        
        # Check selected time steps
        total_time_steps = ds.dims.get('time', 1)
        for t_idx in time_indices:
            # Handle negative indices
            if t_idx < 0:
                t_idx = max(0, total_time_steps + t_idx)
            
            if t_idx >= total_time_steps:
                continue
                
            results['time_steps_checked'].append(t_idx)
            
            # Load data for this time step
            data_t = ds[main_var].isel(time=t_idx)
            is_nan_t = np.isnan(data_t.values)
            
            # Count NaN values in ocean points
            nan_in_ocean = (is_nan_t & ocean_mask.values).sum()
            
            # Count non-NaN values in land points
            non_nan_in_land = (~is_nan_t & ~ocean_mask.values).sum()
            
            total_elements = int(data_t.values.size)

            if nan_in_ocean > 0:
                results['success'] = False
                results['errors'].append(
                    f"Time index {t_idx}: {nan_in_ocean} NaN values in ocean points"
                )
                print(f"    ✗ Time {t_idx}: {nan_in_ocean} NaN in ocean")
            else:
                print(f"    ✓ Time {t_idx}: All ocean points valid")
                print(f"    ✗ Time {t_idx}: {non_nan_in_land*100/total_elements:.2f}% non-NaN in land")
        
        # Summary statistics
        if results['success']:
            print(f"  ✓ SUCCESS: All ocean points are valid (non-NaN)")
        else:
            print(f"  ✗ FAILURE: Found NaN values in ocean points")
            
    except Exception as e:
        results['success'] = False
        results['errors'].append(f"Error processing file: {str(e)}")
        print(f"  ✗ ERROR: {str(e)}")
    
    return results


def check_directory(base_dir: str, mask_path: str, recursive: bool = True, 
                   time_indices: List[int] = None, pattern: str = "*.nc") -> Dict:
    """
    Check all NetCDF and Zarr files in a directory against the mask.
    
    Args:
        base_dir: Base directory containing data files
        mask_path: Path to the mask file
        recursive: Whether to search subdirectories
        time_indices: List of time indices to check for each file
        pattern: File pattern to match (default: *.nc, use *.zarr for zarr files)
        
    Returns:
        Dictionary with overall results
    """
    print("=" * 80)
    print("MASK VALIDITY CHECKER")
    print("=" * 80)
    
    # Load mask
    mask, mask_var_name = load_mask(mask_path)
    ocean_mask = (mask == 1)
    
    # Find all data files (NetCDF and/or Zarr)
    base_path = Path(base_dir)
    if recursive:
        files = sorted(base_path.rglob(pattern))
    else:
        files = sorted(base_path.glob(pattern))
    
    # Exclude the mask file itself
    files = [f for f in files if str(f) != mask_path]
    
    print(f"\nFound {len(files)} data files to check")
    print("=" * 80)
    
    # Check each file
    all_results = []
    for i, file_path in enumerate(files, 1):
        print(f"\n[{i}/{len(files)}] Processing: {file_path.name}")
        print(f"  Path: {file_path}")
        
        result = check_file(str(file_path), ocean_mask, time_indices)
        all_results.append(result)
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    success_count = sum(1 for r in all_results if r['success'])
    failure_count = len(all_results) - success_count
    
    print(f"\nTotal files checked: {len(all_results)}")
    print(f"  ✓ Passed: {success_count}")
    print(f"  ✗ Failed: {failure_count}")
    
    if failure_count > 0:
        print("\nFailed files:")
        for result in all_results:
            if not result['success']:
                print(f"\n  {result['file']}")
                for error in result['errors']:
                    print(f"    - {error}")
    
    return {
        'total_files': len(all_results),
        'passed': success_count,
        'failed': failure_count,
        'results': all_results
    }


def main():
    parser = argparse.ArgumentParser(
        description='Check if all masked ocean points in NetCDF or Zarr files are non-NaN',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Check all NetCDF files in a directory
  python check_mask_validity.py /path/to/data 
  
  # Check all Zarr files in a directory
  python check_mask_validity.py /path/to/data --pattern "*.zarr"
  
  # Check only files in the base directory (not subdirectories)
  python check_mask_validity.py /path/to/data --no-recursive
  
  # Check specific time indices
  python check_mask_validity.py /path/to/data --time-indices 0 100 200 -1

  # Check only specific pattern
  python check_mask_validity.py /path/to/data --pattern "thetao*.nc"
        """
    )
    
    parser.add_argument('base_dir', help='Base directory containing data files (NetCDF or Zarr)')
    parser.add_argument('--mask_path', help='Path to the 3D mask NetCDF file', default="/global/cfs/cdirs/m4259/mapping_files_cmip/target_land_mask_20251103.nc")
    parser.add_argument('--no-recursive', action='store_true', 
                       help='Do not search subdirectories')
    parser.add_argument('--time-indices', type=int, nargs='+', 
                       default=[0, 100, 200, 300, -1],
                       help='Time indices to check (default: 0 100 200 300 -1)')
    parser.add_argument('--pattern', default='*.nc',
                       help='File pattern to match (default: *.nc, use *.zarr for zarr files)')
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.base_dir):
        print(f"Error: Base directory does not exist: {args.base_dir}")
        return 1
    
    if not os.path.exists(args.mask_path):
        print(f"Error: Mask file does not exist: {args.mask_path}")
        return 1
    
    # Run the check
    results = check_directory(
        args.base_dir,
        args.mask_path,
        recursive=not args.no_recursive,
        time_indices=args.time_indices,
        pattern=args.pattern
    )
    
    # Return exit code based on results
    return 0 if results['failed'] == 0 else 1


if __name__ == '__main__':
    import sys
    sys.exit(main())
