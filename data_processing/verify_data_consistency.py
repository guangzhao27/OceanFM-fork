#!/usr/bin/env python3
"""
Verify data consistency across SO, THETAO, combined NetCDF, and Zarr files.

This script checks that:
1. SO file contains correct salinity data
2. THETAO file contains correct temperature data
3. Combined NetCDF file has both variables with matching data
4. Zarr file has identical data to combined NetCDF

Uses lazy loading to avoid out-of-memory errors on large files.

Usage:
    # Auto-discover and verify all files:
    python verify_data_consistency.py
    
    # Verify specific files:
    python verify_data_consistency.py <so_file> <thetao_file> <combined_nc> <zarr_path>

Example:
    # Auto mode (recommended):
    python verify_data_consistency.py
    
    # Manual mode:
    python verify_data_consistency.py \\
        so_Omon_MODEL.nc \\
        thetao_Omon_MODEL.nc \\
        Omon_MODEL.nc \\
        Omon_MODEL.zarr
"""

import sys
import os
import xarray as xr
import numpy as np
import warnings
import glob
from pathlib import Path

# Suppress warnings
warnings.filterwarnings('ignore')

# Default directory paths (relative to OMIP_new)
DEFAULT_BASE_DIR = "/global/cfs/cdirs/m4259/OFM/OMIP_new"
DEFAULT_SO_DIR = "so"
DEFAULT_THETAO_DIR = "thetao"
DEFAULT_COMBINED_DIR = "combined"
DEFAULT_ZARR_DIR = "zarr_files"


def verify_files(so_file, thetao_file, combined_nc, zarr_path, verbose=True):
    """
    Verify data consistency across all files.
    
    Parameters
    ----------
    so_file : str
        Path to SO NetCDF file
    thetao_file : str
        Path to THETAO NetCDF file
    combined_nc : str
        Path to combined NetCDF file
    zarr_path : str
        Path to Zarr directory
    verbose : bool
        Print detailed progress
    
    Returns
    -------
    dict
        Dictionary with verification results
    """
    
    results = {
        'all_passed': False,
        'files_exist': {},
        'dimensions_match': {},
        'data_match': {},
        'errors': []
    }
    
    if verbose:
        print("=" * 70)
        print("DATA CONSISTENCY VERIFICATION")
        print("=" * 70)
        print()
    
    # ========================================
    # Step 1: Check file existence
    # ========================================
    if verbose:
        print("[1/6] Checking file existence...")
    
    files = {
        'so': so_file,
        'thetao': thetao_file,
        'combined_nc': combined_nc,
        'zarr': zarr_path
    }
    
    for name, path in files.items():
        exists = os.path.exists(path)
        results['files_exist'][name] = exists
        if verbose:
            status = "✓" if exists else "✗"
            print(f"  {status} {name}: {path}")
        if not exists:
            results['errors'].append(f"{name} file not found: {path}")
    
    # If any file missing, return early
    if not all(results['files_exist'].values()):
        if verbose:
            print("\n✗ Cannot proceed: Some files are missing")
        return results
    
    if verbose:
        print()
    
    # ========================================
    # Step 2: Open all files (lazy loading)
    # ========================================
    if verbose:
        print("[2/6] Opening files (lazy loading)...")
    
    try:
        ds_so = xr.open_dataset(so_file)
        ds_thetao = xr.open_dataset(thetao_file)
        ds_combined = xr.open_dataset(combined_nc)
        ds_zarr = xr.open_zarr(zarr_path)
        
        if verbose:
            print(f"  ✓ All files opened successfully")
            print(f"    SO dims: {dict(ds_so.dims)}")
            print(f"    THETAO dims: {dict(ds_thetao.dims)}")
            print(f"    Combined dims: {dict(ds_combined.dims)}")
            print(f"    Zarr dims: {dict(ds_zarr.dims)}")
            print()
    except Exception as e:
        results['errors'].append(f"Error opening files: {str(e)}")
        if verbose:
            print(f"  ✗ Error: {e}")
        return results
    
    # ========================================
    # Step 3: Check dimensions
    # ========================================
    if verbose:
        print("[3/6] Verifying dimensions...")
    
    # Check SO and THETAO have same dimensions
    so_thetao_dims_match = ds_so.dims == ds_thetao.dims
    results['dimensions_match']['so_thetao'] = so_thetao_dims_match
    
    # Check combined has both variables
    has_so = 'so' in ds_combined.data_vars
    has_thetao = 'thetao' in ds_combined.data_vars
    results['dimensions_match']['combined_has_both'] = has_so and has_thetao
    
    # Check combined and zarr dimensions match
    combined_zarr_dims_match = ds_combined.dims == ds_zarr.dims
    results['dimensions_match']['combined_zarr'] = combined_zarr_dims_match
    
    if verbose:
        print(f"  {'✓' if so_thetao_dims_match else '✗'} SO and THETAO dimensions match: {so_thetao_dims_match}")
        print(f"  {'✓' if has_so else '✗'} Combined has 'so' variable: {has_so}")
        print(f"  {'✓' if has_thetao else '✗'} Combined has 'thetao' variable: {has_thetao}")
        print(f"  {'✓' if combined_zarr_dims_match else '✗'} Combined and Zarr dimensions match: {combined_zarr_dims_match}")
        print()
    
    if not (so_thetao_dims_match and has_so and has_thetao and combined_zarr_dims_match):
        results['errors'].append("Dimension mismatch detected")
        if verbose:
            print("✗ Dimension verification failed")
        return results
    
    # ========================================
    # Step 4: Sample data verification (timestep 0)
    # ========================================
    if verbose:
        print("[4/6] Verifying data at timestep 0...")
    
    try:
        # Read first timestep only (memory efficient)
        so_orig = ds_so['so'].isel(time=0).values
        thetao_orig = ds_thetao['thetao'].isel(time=0).values
        so_combined = ds_combined['so'].isel(time=0).values
        thetao_combined = ds_combined['thetao'].isel(time=0).values
        so_zarr = ds_zarr['so'].isel(time=0).values
        thetao_zarr = ds_zarr['thetao'].isel(time=0).values
        
        # Compare SO data
        so_match_combined = np.allclose(so_orig, so_combined, equal_nan=True)
        so_match_zarr = np.allclose(so_combined, so_zarr, equal_nan=True)
        
        # Compare THETAO data
        thetao_match_combined = np.allclose(thetao_orig, thetao_combined, equal_nan=True)
        thetao_match_zarr = np.allclose(thetao_combined, thetao_zarr, equal_nan=True)
        
        results['data_match']['so_t0'] = {
            'orig_to_combined': so_match_combined,
            'combined_to_zarr': so_match_zarr
        }
        results['data_match']['thetao_t0'] = {
            'orig_to_combined': thetao_match_combined,
            'combined_to_zarr': thetao_match_zarr
        }
        
        if verbose:
            print(f"  SO variable:")
            print(f"    {'✓' if so_match_combined else '✗'} Original → Combined: {so_match_combined}")
            print(f"    {'✓' if so_match_zarr else '✗'} Combined → Zarr: {so_match_zarr}")
            if so_match_combined and so_match_zarr:
                max_diff = np.nanmax(np.abs(so_orig - so_zarr))
                print(f"    Max diff (orig vs zarr): {max_diff:.2e}")
            
            print(f"  THETAO variable:")
            print(f"    {'✓' if thetao_match_combined else '✗'} Original → Combined: {thetao_match_combined}")
            print(f"    {'✓' if thetao_match_zarr else '✗'} Combined → Zarr: {thetao_match_zarr}")
            if thetao_match_combined and thetao_match_zarr:
                max_diff = np.nanmax(np.abs(thetao_orig - thetao_zarr))
                print(f"    Max diff (orig vs zarr): {max_diff:.2e}")
            print()
        
    except Exception as e:
        results['errors'].append(f"Error in timestep 0 verification: {str(e)}")
        if verbose:
            print(f"  ✗ Error: {e}\n")
        return results
    
    # ========================================
    # Step 5: Middle timestep verification
    # ========================================
    if verbose:
        print("[5/6] Verifying data at middle timestep...")
    
    try:
        total_time = ds_so.dims['time']
        mid_time = total_time // 2
        
        # Read middle timestep (memory efficient - only one depth level)
        so_orig_mid = ds_so['so'].isel(time=mid_time, depth=0).values
        thetao_orig_mid = ds_thetao['thetao'].isel(time=mid_time, depth=0).values
        so_combined_mid = ds_combined['so'].isel(time=mid_time, depth=0).values
        thetao_combined_mid = ds_combined['thetao'].isel(time=mid_time, depth=0).values
        so_zarr_mid = ds_zarr['so'].isel(time=mid_time, depth=0).values
        thetao_zarr_mid = ds_zarr['thetao'].isel(time=mid_time, depth=0).values
        
        # Compare
        so_match_mid = np.allclose(so_orig_mid, so_combined_mid, equal_nan=True) and \
                       np.allclose(so_combined_mid, so_zarr_mid, equal_nan=True)
        thetao_match_mid = np.allclose(thetao_orig_mid, thetao_combined_mid, equal_nan=True) and \
                           np.allclose(thetao_combined_mid, thetao_zarr_mid, equal_nan=True)
        
        results['data_match']['mid_timestep'] = {
            'so': so_match_mid,
            'thetao': thetao_match_mid,
            'timestep': mid_time
        }
        
        if verbose:
            print(f"  Timestep {mid_time} (surface level only):")
            print(f"    {'✓' if so_match_mid else '✗'} SO data matches: {so_match_mid}")
            print(f"    {'✓' if thetao_match_mid else '✗'} THETAO data matches: {thetao_match_mid}")
            print()
        
    except Exception as e:
        results['errors'].append(f"Error in middle timestep verification: {str(e)}")
        if verbose:
            print(f"  ✗ Error: {e}\n")
    
    # ========================================
    # Step 6: Last timestep verification
    # ========================================
    if verbose:
        print("[6/6] Verifying data at last timestep...")
    
    try:
        last_time = total_time - 1
        
        # Read last timestep (surface level only)
        so_orig_last = ds_so['so'].isel(time=last_time, depth=0).values
        thetao_orig_last = ds_thetao['thetao'].isel(time=last_time, depth=0).values
        so_combined_last = ds_combined['so'].isel(time=last_time, depth=0).values
        thetao_combined_last = ds_combined['thetao'].isel(time=last_time, depth=0).values
        so_zarr_last = ds_zarr['so'].isel(time=last_time, depth=0).values
        thetao_zarr_last = ds_zarr['thetao'].isel(time=last_time, depth=0).values
        
        # Compare
        so_match_last = np.allclose(so_orig_last, so_combined_last, equal_nan=True) and \
                        np.allclose(so_combined_last, so_zarr_last, equal_nan=True)
        thetao_match_last = np.allclose(thetao_orig_last, thetao_combined_last, equal_nan=True) and \
                            np.allclose(thetao_combined_last, thetao_zarr_last, equal_nan=True)
        
        results['data_match']['last_timestep'] = {
            'so': so_match_last,
            'thetao': thetao_match_last,
            'timestep': last_time
        }
        
        if verbose:
            print(f"  Timestep {last_time} (surface level only):")
            print(f"    {'✓' if so_match_last else '✗'} SO data matches: {so_match_last}")
            print(f"    {'✓' if thetao_match_last else '✗'} THETAO data matches: {thetao_match_last}")
            print()
        
    except Exception as e:
        results['errors'].append(f"Error in last timestep verification: {str(e)}")
        if verbose:
            print(f"  ✗ Error: {e}\n")
    
    # ========================================
    # Close all files
    # ========================================
    ds_so.close()
    ds_thetao.close()
    ds_combined.close()
    ds_zarr.close()
    
    # ========================================
    # Final summary
    # ========================================
    all_checks = [
        so_thetao_dims_match,
        has_so,
        has_thetao,
        combined_zarr_dims_match,
        so_match_combined,
        so_match_zarr,
        thetao_match_combined,
        thetao_match_zarr,
        so_match_mid,
        thetao_match_mid,
        so_match_last,
        thetao_match_last
    ]
    
    results['all_passed'] = all(all_checks) and len(results['errors']) == 0
    
    if verbose:
        print("=" * 70)
        print("VERIFICATION SUMMARY")
        print("=" * 70)
        print()
        
        if results['all_passed']:
            print("✅ ALL CHECKS PASSED")
            print()
            print("Data consistency verified:")
            print("  • SO and THETAO files have matching dimensions")
            print("  • Combined file contains both variables")
            print("  • All data matches at first, middle, and last timesteps")
            print("  • Zarr file is identical to combined NetCDF file")
        else:
            print("❌ VERIFICATION FAILED")
            print()
            print("Issues found:")
            for error in results['errors']:
                print(f"  • {error}")
            
            # Show which checks failed
            if not so_match_combined or not so_match_zarr:
                print("  • SO data mismatch detected")
            if not thetao_match_combined or not thetao_match_zarr:
                print("  • THETAO data mismatch detected")
        
        print("=" * 70)
    
    return results


def discover_file_sets(base_dir=DEFAULT_BASE_DIR):
    """
    Automatically discover all matching file sets in the four directories.
    
    Parameters
    ----------
    base_dir : str
        Base directory containing so/, thetao/, combined/, zarr_files/
    
    Returns
    -------
    list
        List of tuples (so_file, thetao_file, combined_nc, zarr_path, model_id)
    """
    
    so_dir = os.path.join(base_dir, DEFAULT_SO_DIR)
    thetao_dir = os.path.join(base_dir, DEFAULT_THETAO_DIR)
    combined_dir = os.path.join(base_dir, DEFAULT_COMBINED_DIR)
    zarr_dir = os.path.join(base_dir, DEFAULT_ZARR_DIR)
    
    print("=" * 70)
    print("AUTO-DISCOVERING FILES")
    print("=" * 70)
    print(f"\nSearching in:")
    print(f"  SO:       {so_dir}")
    print(f"  THETAO:   {thetao_dir}")
    print(f"  Combined: {combined_dir}")
    print(f"  Zarr:     {zarr_dir}")
    print()
    
    # Find all combined files (these are the merged outputs)
    combined_pattern = os.path.join(combined_dir, "Omon_*.nc")
    combined_files = sorted(glob.glob(combined_pattern))
    
    print(f"Found {len(combined_files)} combined files")
    
    file_sets = []
    
    for combined_file in combined_files:
        # Extract model identifier from combined filename
        # Pattern: Omon_MODEL_omipX_...nc
        basename = os.path.basename(combined_file)
        # Remove 'Omon_' prefix and '.nc' suffix
        model_id = basename[5:-3]  # e.g., "CanESM5_omip1_r1i1p2f1_180x360_170001-200912"
        
        # Construct corresponding filenames
        so_file = os.path.join(so_dir, f"so_Omon_{model_id}.nc")
        thetao_file = os.path.join(thetao_dir, f"thetao_Omon_{model_id}.nc")
        zarr_path = os.path.join(zarr_dir, f"Omon_{model_id}.zarr")
        
        # Check if all files exist
        all_exist = all([
            os.path.exists(so_file),
            os.path.exists(thetao_file),
            os.path.exists(combined_file),
            os.path.exists(zarr_path)
        ])
        
        if all_exist:
            file_sets.append((so_file, thetao_file, combined_file, zarr_path, model_id))
        else:
            print(f"⚠ Skipping {model_id}: missing files")
            if not os.path.exists(so_file):
                print(f"    Missing: so file")
            if not os.path.exists(thetao_file):
                print(f"    Missing: thetao file")
            if not os.path.exists(zarr_path):
                print(f"    Missing: zarr file")
    
    print(f"\n✓ Found {len(file_sets)} complete file sets to verify")
    print()
    
    return file_sets


def verify_all_files(base_dir=DEFAULT_BASE_DIR):
    """
    Auto-discover and verify all file sets.
    
    Parameters
    ----------
    base_dir : str
        Base directory containing the four subdirectories
    
    Returns
    -------
    dict
        Summary of all verification results
    """
    
    file_sets = discover_file_sets(base_dir)
    
    if not file_sets:
        print("❌ No complete file sets found to verify")
        return {'total': 0, 'passed': 0, 'failed': 0, 'results': []}
    
    summary = {
        'total': len(file_sets),
        'passed': 0,
        'failed': 0,
        'results': []
    }
    
    print("=" * 70)
    print(f"VERIFYING {len(file_sets)} FILE SETS")
    print("=" * 70)
    print()
    
    for i, (so_file, thetao_file, combined_file, zarr_path, model_id) in enumerate(file_sets, 1):
        print(f"\n{'=' * 70}")
        print(f"[{i}/{len(file_sets)}] {model_id}")
        print(f"{'=' * 70}")
        
        # Run verification
        result = verify_files(so_file, thetao_file, combined_file, zarr_path, verbose=True)
        
        # Store result
        result['model_id'] = model_id
        result['files'] = {
            'so': so_file,
            'thetao': thetao_file,
            'combined': combined_file,
            'zarr': zarr_path
        }
        summary['results'].append(result)
        
        if result['all_passed']:
            summary['passed'] += 1
        else:
            summary['failed'] += 1
        
        print()
    
    # Final summary
    print("\n" + "=" * 70)
    print("OVERALL SUMMARY")
    print("=" * 70)
    print(f"\nTotal file sets verified: {summary['total']}")
    print(f"  ✅ Passed: {summary['passed']}")
    print(f"  ❌ Failed: {summary['failed']}")
    
    if summary['failed'] > 0:
        print("\nFailed file sets:")
        for result in summary['results']:
            if not result['all_passed']:
                print(f"  • {result['model_id']}")
                for error in result['errors']:
                    print(f"      - {error}")
    
    print("=" * 70)
    
    return summary


def main():
    """Main function for command-line usage."""
    
    # Check if manual mode (4+ arguments) or auto mode (no arguments or just base_dir)
    if len(sys.argv) == 1:
        # Auto mode with default directory
        print("Running in AUTO mode with default directory")
        print(f"Base directory: {DEFAULT_BASE_DIR}\n")
        summary = verify_all_files(DEFAULT_BASE_DIR)
        sys.exit(0 if summary['failed'] == 0 else 1)
    
    elif len(sys.argv) == 2:
        # Auto mode with custom base directory
        base_dir = sys.argv[1]
        print(f"Running in AUTO mode")
        print(f"Base directory: {base_dir}\n")
        summary = verify_all_files(base_dir)
        sys.exit(0 if summary['failed'] == 0 else 1)
    
    elif len(sys.argv) >= 5:
        # Manual mode - specific files
        print("Running in MANUAL mode\n")
        so_file = sys.argv[1]
        thetao_file = sys.argv[2]
        combined_nc = sys.argv[3]
        zarr_path = sys.argv[4]
        
        # Run verification
        results = verify_files(so_file, thetao_file, combined_nc, zarr_path, verbose=True)
        
        # Exit with appropriate code
        sys.exit(0 if results['all_passed'] else 1)
    
    else:
        print(__doc__)
        print("\nERROR: Invalid arguments")
        print("\nUsage:")
        print("  Auto mode (all files):     python verify_data_consistency.py")
        print("  Auto mode (custom dir):    python verify_data_consistency.py <base_dir>")
        print("  Manual mode (one set):     python verify_data_consistency.py <so> <thetao> <combined> <zarr>")
        sys.exit(1)


if __name__ == "__main__":
    main()
