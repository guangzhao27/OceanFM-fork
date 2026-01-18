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
DEFAULT_COMBINED_DIR = "combined_with_wind"
DEFAULT_ZARR_DIR = "zarr_files_with_wind"
DEFAULT_UAS_DIR = "/global/cfs/cdirs/m4259/OFM/OMIP_new/uas"
DEFAULT_ZARR_WIND_DIR = "zarr_files_with_wind"
DEFAULT_VAS_DIR = "/global/cfs/cdirs/m4259/OFM/OMIP_new/vas"

# UAS file mappings for OMIP1 and OMIP2
UAS_FILE_OMIP1 = "uas_Omon_NCEP_omip1_180x360_194801-200912.nc"
UAS_FILE_OMIP2 = "uas_Omon_JRAv13_omip2_180x360_195801-201812.nc"
VAS_FILE_OMIP1 = "vas_Omon_NCEP_omip1_180x360_194801-200912.nc"
VAS_FILE_OMIP2 = "vas_Omon_JRAv13_omip2_180x360_195801-201812.nc"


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

    # Wind variables presence in combined and zarr
    has_uas_combined = 'uas' in ds_combined.data_vars
    has_vas_combined = 'vas' in ds_combined.data_vars
    has_uas_zarr = 'uas' in ds_zarr.data_vars
    has_vas_zarr = 'vas' in ds_zarr.data_vars
    results['dimensions_match']['combined_has_wind'] = has_uas_combined and has_vas_combined
    results['dimensions_match']['zarr_has_wind'] = has_uas_zarr and has_vas_zarr
    
    if verbose:
        print(f"  {'✓' if so_thetao_dims_match else '✗'} SO and THETAO dimensions match: {so_thetao_dims_match}")
        print(f"  {'✓' if has_so else '✗'} Combined has 'so' variable: {has_so}")
        print(f"  {'✓' if has_thetao else '✗'} Combined has 'thetao' variable: {has_thetao}")
        print(f"  {'✓' if has_uas_combined else '✗'} Combined has 'uas' variable: {has_uas_combined}")
        print(f"  {'✓' if has_vas_combined else '✗'} Combined has 'vas' variable: {has_vas_combined}")
        print(f"  {'✓' if has_uas_zarr else '✗'} Zarr has 'uas' variable: {has_uas_zarr}")
        print(f"  {'✓' if has_vas_zarr else '✗'} Zarr has 'vas' variable: {has_vas_zarr}")
        print(f"  {'✓' if combined_zarr_dims_match else '✗'} Combined and Zarr dimensions match: {combined_zarr_dims_match}")
        print()
    
    if not (so_thetao_dims_match and has_so and has_thetao and combined_zarr_dims_match and has_uas_combined and has_vas_combined and has_uas_zarr and has_vas_zarr):
        results['errors'].append("Dimension mismatch detected")
        if verbose:
            print("✗ Dimension verification failed")
        return results
    
    # ========================================
    # Step 3a: Check time length relationship with UAS
    # ========================================
    if verbose:
        print("[3a/6] Checking time length relationship with UAS...")
    
    # Extract OMIP version from combined filename
    combined_basename = os.path.basename(combined_nc)
    omip_version = None
    if "omip1" in combined_basename:
        omip_version = "omip1"
    elif "omip2" in combined_basename:
        omip_version = "omip2"
    
    uas_check_passed = True
    uas_time_multiple = None
    
    if omip_version:
        # Determine which UAS file to use
        if omip_version == "omip1":
            uas_file = os.path.join(DEFAULT_UAS_DIR, UAS_FILE_OMIP1)
        else:  # omip2
            uas_file = os.path.join(DEFAULT_UAS_DIR, UAS_FILE_OMIP2)
        
        if os.path.exists(uas_file):
            try:
                ds_uas = xr.open_dataset(uas_file)
                uas_time_len = ds_uas.dims.get('time', 0)
                combined_time_len = ds_combined.dims.get('time', 0)
                
                # Check if combined_time_len is an integer multiple of uas_time_len
                if uas_time_len > 0:
                    if combined_time_len % uas_time_len == 0:
                        uas_time_multiple = combined_time_len // uas_time_len
                        if verbose:
                            print(f"  ✓ Combined time length is {uas_time_multiple}x UAS time length")
                            print(f"    Combined: {combined_time_len} timesteps")
                            print(f"    UAS ({omip_version}): {uas_time_len} timesteps")
                    else:
                        uas_check_passed = False
                        results['errors'].append(
                            f"Combined time length ({combined_time_len}) is not an integer multiple of "
                            f"UAS time length ({uas_time_len}) for {omip_version}"
                        )
                        if verbose:
                            print(f"  ✗ Combined time length ({combined_time_len}) is NOT a multiple of "
                                  f"UAS time length ({uas_time_len})")
                            print(f"    Remainder: {combined_time_len % uas_time_len}")
                
                ds_uas.close()
            except Exception as e:
                results['errors'].append(f"Error checking UAS time length: {str(e)}")
                if verbose:
                    print(f"  ✗ Error checking UAS: {e}")
                uas_check_passed = False
        else:
            if verbose:
                print(f"  ⚠ UAS file not found: {uas_file}")
                print(f"    Skipping UAS time length check")
    else:
        if verbose:
            print(f"  ⚠ Could not determine OMIP version from {combined_basename}")
            print(f"    Skipping UAS time length check")
    
    if verbose:
        print()
    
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

        # Wind variables (uas/vas) at t0 based on OMIP version
        uas_t0 = {'orig_to_combined': False, 'combined_to_zarr': False}
        vas_t0 = {'orig_to_combined': False, 'combined_to_zarr': False}
        if omip_version == 'omip1':
            uas_path = os.path.join(DEFAULT_UAS_DIR, UAS_FILE_OMIP1)
            vas_path = os.path.join(DEFAULT_VAS_DIR, VAS_FILE_OMIP1)
        elif omip_version == 'omip2':
            uas_path = os.path.join(DEFAULT_UAS_DIR, UAS_FILE_OMIP2)
            vas_path = os.path.join(DEFAULT_VAS_DIR, VAS_FILE_OMIP2)
        else:
            uas_path = None
            vas_path = None

        if uas_path and vas_path and os.path.exists(uas_path) and os.path.exists(vas_path):
            ds_uas_src = xr.open_dataset(uas_path)
            ds_vas_src = xr.open_dataset(vas_path)
            try:
                uas_src_t0 = ds_uas_src['uas'].isel(time=0).values
                vas_src_t0 = ds_vas_src['vas'].isel(time=0).values
                uas_comb_t0 = ds_combined['uas'].isel(time=0).values
                vas_comb_t0 = ds_combined['vas'].isel(time=0).values
                uas_zarr_t0 = ds_zarr['uas'].isel(time=0).values
                vas_zarr_t0 = ds_zarr['vas'].isel(time=0).values
                uas_t0['orig_to_combined'] = np.allclose(uas_src_t0, uas_comb_t0, equal_nan=True)
                vas_t0['orig_to_combined'] = np.allclose(vas_src_t0, vas_comb_t0, equal_nan=True)
                uas_t0['combined_to_zarr'] = np.allclose(uas_comb_t0, uas_zarr_t0, equal_nan=True)
                vas_t0['combined_to_zarr'] = np.allclose(vas_comb_t0, vas_zarr_t0, equal_nan=True)
            finally:
                ds_uas_src.close()
                ds_vas_src.close()
        else:
            results['errors'].append("UAS/VAS source files missing for wind comparison at t0")

        results['data_match']['uas_t0'] = uas_t0
        results['data_match']['vas_t0'] = vas_t0
        if verbose:
            print(f"  UAS variable:")
            print(f"    {'✓' if uas_t0['orig_to_combined'] else '✗'} Source → Combined: {uas_t0['orig_to_combined']}")
            print(f"    {'✓' if uas_t0['combined_to_zarr'] else '✗'} Combined → Zarr: {uas_t0['combined_to_zarr']}")
            print(f"  VAS variable:")
            print(f"    {'✓' if vas_t0['orig_to_combined'] else '✗'} Source → Combined: {vas_t0['orig_to_combined']}")
            print(f"    {'✓' if vas_t0['combined_to_zarr'] else '✗'} Combined → Zarr: {vas_t0['combined_to_zarr']}")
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

        # Wind mid-timestep using modulo mapping of source time
        uas_mid_ok = False
        vas_mid_ok = False
        if omip_version == 'omip1':
            uas_path = os.path.join(DEFAULT_UAS_DIR, UAS_FILE_OMIP1)
            vas_path = os.path.join(DEFAULT_VAS_DIR, VAS_FILE_OMIP1)
        elif omip_version == 'omip2':
            uas_path = os.path.join(DEFAULT_UAS_DIR, UAS_FILE_OMIP2)
            vas_path = os.path.join(DEFAULT_VAS_DIR, VAS_FILE_OMIP2)
        else:
            uas_path = None
            vas_path = None
        if uas_path and vas_path and os.path.exists(uas_path) and os.path.exists(vas_path):
            ds_uas_src = xr.open_dataset(uas_path)
            ds_vas_src = xr.open_dataset(vas_path)
            try:
                src_time = ds_uas_src.dims.get('time', 0)
                idx = (mid_time % src_time) if src_time else 0
                uas_src_mid = ds_uas_src['uas'].isel(time=idx).values
                vas_src_mid = ds_vas_src['vas'].isel(time=idx).values
                uas_comb_mid = ds_combined['uas'].isel(time=mid_time).values
                vas_comb_mid = ds_combined['vas'].isel(time=mid_time).values
                uas_zarr_mid = ds_zarr['uas'].isel(time=mid_time).values
                vas_zarr_mid = ds_zarr['vas'].isel(time=mid_time).values
                uas_mid_ok = np.allclose(uas_src_mid, uas_comb_mid, equal_nan=True) and np.allclose(uas_comb_mid, uas_zarr_mid, equal_nan=True)
                vas_mid_ok = np.allclose(vas_src_mid, vas_comb_mid, equal_nan=True) and np.allclose(vas_comb_mid, vas_zarr_mid, equal_nan=True)
            finally:
                ds_uas_src.close()
                ds_vas_src.close()
        
        results['data_match']['mid_timestep'] = {
            'so': so_match_mid,
            'thetao': thetao_match_mid,
            'uas': uas_mid_ok,
            'vas': vas_mid_ok,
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

        # Wind last-timestep using modulo mapping of source time
        uas_last_ok = False
        vas_last_ok = False
        if omip_version == 'omip1':
            uas_path = os.path.join(DEFAULT_UAS_DIR, UAS_FILE_OMIP1)
            vas_path = os.path.join(DEFAULT_VAS_DIR, VAS_FILE_OMIP1)
        elif omip_version == 'omip2':
            uas_path = os.path.join(DEFAULT_UAS_DIR, UAS_FILE_OMIP2)
            vas_path = os.path.join(DEFAULT_VAS_DIR, VAS_FILE_OMIP2)
        else:
            uas_path = None
            vas_path = None
        if uas_path and vas_path and os.path.exists(uas_path) and os.path.exists(vas_path):
            ds_uas_src = xr.open_dataset(uas_path)
            ds_vas_src = xr.open_dataset(vas_path)
            try:
                src_time = ds_uas_src.dims.get('time', 0)
                idx = ((last_time) % src_time) if src_time else 0
                uas_src_last = ds_uas_src['uas'].isel(time=idx).values
                vas_src_last = ds_vas_src['vas'].isel(time=idx).values
                uas_comb_last = ds_combined['uas'].isel(time=last_time).values
                vas_comb_last = ds_combined['vas'].isel(time=last_time).values
                uas_zarr_last = ds_zarr['uas'].isel(time=last_time).values
                vas_zarr_last = ds_zarr['vas'].isel(time=last_time).values
                uas_last_ok = np.allclose(uas_src_last, uas_comb_last, equal_nan=True) and np.allclose(uas_comb_last, uas_zarr_last, equal_nan=True)
                vas_last_ok = np.allclose(vas_src_last, vas_comb_last, equal_nan=True) and np.allclose(vas_comb_last, vas_zarr_last, equal_nan=True)
            finally:
                ds_uas_src.close()
                ds_vas_src.close()
        
        results['data_match']['last_timestep'] = {
            'so': so_match_last,
            'thetao': thetao_match_last,
            'uas': uas_last_ok,
            'vas': vas_last_ok,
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
        has_uas_combined,
        has_vas_combined,
        has_uas_zarr,
        has_vas_zarr,
        uas_check_passed,
        so_match_combined,
        so_match_zarr,
        thetao_match_combined,
        thetao_match_zarr,
        results['data_match']['uas_t0']['orig_to_combined'],
        results['data_match']['uas_t0']['combined_to_zarr'],
        results['data_match']['vas_t0']['orig_to_combined'],
        results['data_match']['vas_t0']['combined_to_zarr'],
        so_match_mid,
        thetao_match_mid,
        results['data_match']['mid_timestep']['uas'],
        results['data_match']['mid_timestep']['vas'],
        so_match_last,
        thetao_match_last,
        results['data_match']['last_timestep']['uas'],
        results['data_match']['last_timestep']['vas']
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
            print("  • Combined time length is a multiple of UAS time length")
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
            if not results['data_match']['uas_t0']['orig_to_combined'] or not results['data_match']['uas_t0']['combined_to_zarr']:
                print("  • UAS data mismatch detected (t0)")
            if not results['data_match']['vas_t0']['orig_to_combined'] or not results['data_match']['vas_t0']['combined_to_zarr']:
                print("  • VAS data mismatch detected (t0)")
            if not results['data_match']['mid_timestep']['uas']:
                print("  • UAS data mismatch detected (mid)")
            if not results['data_match']['mid_timestep']['vas']:
                print("  • VAS data mismatch detected (mid)")
            if not results['data_match']['last_timestep']['uas']:
                print("  • UAS data mismatch detected (last)")
            if not results['data_match']['last_timestep']['vas']:
                print("  • VAS data mismatch detected (last)")
        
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


# ============================================================
# Wind Zarr verification (uas/vas added products)
# ============================================================

def verify_wind_zarr(so_file, thetao_file, uas_file, vas_file, zarr_path, verbose=True):
    """Verify consistency between source fields (so/thetao/uas/vas) and wind-augmented Zarr."""

    results = {
        'all_passed': False,
        'files_exist': {},
        'dimensions_match': {},
        'data_match': {},
        'errors': []
    }

    if verbose:
        print("=" * 70)
        print("WIND ZARR CONSISTENCY VERIFICATION")
        print("=" * 70)
        print()

    # Step 1: existence
    files = {
        'so': so_file,
        'thetao': thetao_file,
        'uas': uas_file,
        'vas': vas_file,
        'zarr': zarr_path
    }

    if verbose:
        print("[1/5] Checking file existence...")
    for name, path in files.items():
        exists = os.path.exists(path)
        results['files_exist'][name] = exists
        if verbose:
            status = "✓" if exists else "✗"
            print(f"  {status} {name}: {path}")
        if not exists:
            results['errors'].append(f"{name} file not found: {path}")

    if not all(results['files_exist'].values()):
        if verbose:
            print("\n✗ Cannot proceed: Some files are missing")
        return results

    if verbose:
        print()

    # Step 2: open datasets (lazy)
    if verbose:
        print("[2/5] Opening files (lazy loading)...")
    try:
        ds_so = xr.open_dataset(so_file)
        ds_thetao = xr.open_dataset(thetao_file)
        ds_uas = xr.open_dataset(uas_file)
        ds_vas = xr.open_dataset(vas_file)
        ds_zarr = xr.open_zarr(zarr_path)

        if verbose:
            print("  ✓ All files opened successfully")
            print(f"    SO dims: {dict(ds_so.dims)}")
            print(f"    THETAO dims: {dict(ds_thetao.dims)}")
            print(f"    UAS dims: {dict(ds_uas.dims)}")
            print(f"    VAS dims: {dict(ds_vas.dims)}")
            print(f"    Zarr dims: {dict(ds_zarr.dims)}")
            print()
    except Exception as e:
        results['errors'].append(f"Error opening files: {str(e)}")
        if verbose:
            print(f"  ✗ Error: {e}")
        return results

    # Step 3: dimension checks
    if verbose:
        print("[3/5] Verifying dimensions...")

    so_thetao_dims_match = ds_so.dims == ds_thetao.dims
    results['dimensions_match']['so_thetao'] = so_thetao_dims_match

    # zarr should contain so, thetao, uas, vas
    has_so = 'so' in ds_zarr.data_vars
    has_thetao = 'thetao' in ds_zarr.data_vars
    has_uas = 'uas' in ds_zarr.data_vars
    has_vas = 'vas' in ds_zarr.data_vars

    # shape checks
    zarr_time = ds_zarr.dims.get('time', 0)
    so_time = ds_so.dims.get('time', 0)
    thetao_time = ds_thetao.dims.get('time', 0)
    uas_time = ds_uas.dims.get('time', 0)
    vas_time = ds_vas.dims.get('time', 0)

    time_matches_so = zarr_time == so_time == thetao_time
    lat_matches = ds_zarr.dims.get('lat', None) == ds_so.dims.get('lat', None) == ds_uas.dims.get('lat', None)
    lon_matches = ds_zarr.dims.get('lon', None) == ds_so.dims.get('lon', None) == ds_uas.dims.get('lon', None)

    # zarr depth should match so/thetao depth for 4D vars
    depth_matches = ('depth' in ds_zarr.dims and 'depth' in ds_so.dims and ds_zarr.dims['depth'] == ds_so.dims['depth']) if 'depth' in ds_zarr.dims else True

    results['dimensions_match'].update({
        'zarr_has_so': has_so,
        'zarr_has_thetao': has_thetao,
        'zarr_has_uas': has_uas,
        'zarr_has_vas': has_vas,
        'time_matches_so': time_matches_so,
        'lat_matches': lat_matches,
        'lon_matches': lon_matches,
        'depth_matches': depth_matches
    })

    if verbose:
        print(f"  {'✓' if so_thetao_dims_match else '✗'} SO and THETAO dimensions match: {so_thetao_dims_match}")
        print(f"  {'✓' if has_so else '✗'} Zarr has 'so'")
        print(f"  {'✓' if has_thetao else '✗'} Zarr has 'thetao'")
        print(f"  {'✓' if has_uas else '✗'} Zarr has 'uas'")
        print(f"  {'✓' if has_vas else '✗'} Zarr has 'vas'")
        print(f"  {'✓' if time_matches_so else '✗'} Time dims match so/thetao: {time_matches_so}")
        print(f"  {'✓' if lat_matches else '✗'} Lat dims match")
        print(f"  {'✓' if lon_matches else '✗'} Lon dims match")
        print(f"  {'✓' if depth_matches else '✗'} Depth dims match")
        print()

    if not (so_thetao_dims_match and has_so and has_thetao and has_uas and has_vas and time_matches_so and lat_matches and lon_matches and depth_matches):
        results['errors'].append("Dimension mismatch detected")
        if verbose:
            print("✗ Dimension verification failed")
        return results

    # Step 4: data checks at t0, mid, last
    if verbose:
        print("[4/5] Verifying data samples...")

    try:
        # times for checks
        total_time = zarr_time
        mid_time = total_time // 2
        last_time = total_time - 1

        # helper to map wind timestep to source index
        def wind_idx(t):
            return t % uas_time if uas_time else 0

        # t0
        so_orig_t0 = ds_so['so'].isel(time=0).values
        thetao_orig_t0 = ds_thetao['thetao'].isel(time=0).values
        so_zarr_t0 = ds_zarr['so'].isel(time=0).values
        thetao_zarr_t0 = ds_zarr['thetao'].isel(time=0).values
        uas_src_t0 = ds_uas['uas'].isel(time=0).values
        vas_src_t0 = ds_vas['vas'].isel(time=0).values
        uas_zarr_t0 = ds_zarr['uas'].isel(time=0).values
        vas_zarr_t0 = ds_zarr['vas'].isel(time=0).values

        so_t0_ok = np.allclose(so_orig_t0, so_zarr_t0, equal_nan=True)
        thetao_t0_ok = np.allclose(thetao_orig_t0, thetao_zarr_t0, equal_nan=True)
        uas_t0_ok = np.allclose(uas_src_t0, uas_zarr_t0, equal_nan=True)
        vas_t0_ok = np.allclose(vas_src_t0, vas_zarr_t0, equal_nan=True)

        # mid (surface only for so/thetao)
        so_orig_mid = ds_so['so'].isel(time=mid_time, depth=0).values
        thetao_orig_mid = ds_thetao['thetao'].isel(time=mid_time, depth=0).values
        so_zarr_mid = ds_zarr['so'].isel(time=mid_time, depth=0).values
        thetao_zarr_mid = ds_zarr['thetao'].isel(time=mid_time, depth=0).values
        wind_mid_idx = wind_idx(mid_time)
        uas_src_mid = ds_uas['uas'].isel(time=wind_mid_idx).values
        vas_src_mid = ds_vas['vas'].isel(time=wind_mid_idx).values
        uas_zarr_mid = ds_zarr['uas'].isel(time=mid_time).values
        vas_zarr_mid = ds_zarr['vas'].isel(time=mid_time).values

        so_mid_ok = np.allclose(so_orig_mid, so_zarr_mid, equal_nan=True)
        thetao_mid_ok = np.allclose(thetao_orig_mid, thetao_zarr_mid, equal_nan=True)
        uas_mid_ok = np.allclose(uas_src_mid, uas_zarr_mid, equal_nan=True)
        vas_mid_ok = np.allclose(vas_src_mid, vas_zarr_mid, equal_nan=True)

        # last (surface for so/thetao)
        so_orig_last = ds_so['so'].isel(time=last_time, depth=0).values
        thetao_orig_last = ds_thetao['thetao'].isel(time=last_time, depth=0).values
        so_zarr_last = ds_zarr['so'].isel(time=last_time, depth=0).values
        thetao_zarr_last = ds_zarr['thetao'].isel(time=last_time, depth=0).values
        wind_last_idx = wind_idx(last_time)
        uas_src_last = ds_uas['uas'].isel(time=wind_last_idx).values
        vas_src_last = ds_vas['vas'].isel(time=wind_last_idx).values
        uas_zarr_last = ds_zarr['uas'].isel(time=last_time).values
        vas_zarr_last = ds_zarr['vas'].isel(time=last_time).values

        so_last_ok = np.allclose(so_orig_last, so_zarr_last, equal_nan=True)
        thetao_last_ok = np.allclose(thetao_orig_last, thetao_zarr_last, equal_nan=True)
        uas_last_ok = np.allclose(uas_src_last, uas_zarr_last, equal_nan=True)
        vas_last_ok = np.allclose(vas_src_last, vas_zarr_last, equal_nan=True)

        results['data_match'] = {
            't0': {'so': so_t0_ok, 'thetao': thetao_t0_ok, 'uas': uas_t0_ok, 'vas': vas_t0_ok},
            'mid': {'so': so_mid_ok, 'thetao': thetao_mid_ok, 'uas': uas_mid_ok, 'vas': vas_mid_ok, 'timestep': mid_time},
            'last': {'so': so_last_ok, 'thetao': thetao_last_ok, 'uas': uas_last_ok, 'vas': vas_last_ok, 'timestep': last_time},
            'time_multiple': uas_time if uas_time else None
        }

        if verbose:
            print(f"  Timestep 0: so {so_t0_ok}, thetao {thetao_t0_ok}, uas {uas_t0_ok}, vas {vas_t0_ok}")
            print(f"  Timestep {mid_time}: so {so_mid_ok}, thetao {thetao_mid_ok}, uas {uas_mid_ok}, vas {vas_mid_ok}")
            print(f"  Timestep {last_time}: so {so_last_ok}, thetao {thetao_last_ok}, uas {uas_last_ok}, vas {vas_last_ok}")
            print()

    except Exception as e:
        results['errors'].append(f"Error in data verification: {str(e)}")
        if verbose:
            print(f"  ✗ Error: {e}\n")
        return results

    # close files
    ds_so.close(); ds_thetao.close(); ds_uas.close(); ds_vas.close(); ds_zarr.close()

    # final pass flag
    all_checks = [
        so_thetao_dims_match,
        has_so, has_thetao, has_uas, has_vas,
        time_matches_so, lat_matches, lon_matches, depth_matches,
        results['data_match']['t0']['so'], results['data_match']['t0']['thetao'], results['data_match']['t0']['uas'], results['data_match']['t0']['vas'],
        results['data_match']['mid']['so'], results['data_match']['mid']['thetao'], results['data_match']['mid']['uas'], results['data_match']['mid']['vas'],
        results['data_match']['last']['so'], results['data_match']['last']['thetao'], results['data_match']['last']['uas'], results['data_match']['last']['vas']
    ]

    results['all_passed'] = all(all_checks) and len(results['errors']) == 0

    if verbose:
        print("=" * 70)
        print("WIND ZARR SUMMARY")
        print("=" * 70)
        if results['all_passed']:
            print("✅ ALL CHECKS PASSED")
        else:
            print("❌ VERIFICATION FAILED")
            for err in results['errors']:
                print(f"  • {err}")
        print("=" * 70)

    return results


def discover_wind_file_sets(base_dir=DEFAULT_BASE_DIR):
    """Discover wind-augmented Zarr files and corresponding sources."""

    so_dir = os.path.join(base_dir, DEFAULT_SO_DIR)
    thetao_dir = os.path.join(base_dir, DEFAULT_THETAO_DIR)
    zarr_wind_dir = os.path.join(base_dir, DEFAULT_ZARR_WIND_DIR)

    print("=" * 70)
    print("AUTO-DISCOVERING WIND ZARR FILES")
    print("=" * 70)
    print(f"\nSearching in:")
    print(f"  SO:       {so_dir}")
    print(f"  THETAO:   {thetao_dir}")
    print(f"  Zarr(w):  {zarr_wind_dir}")
    print()

    pattern = os.path.join(zarr_wind_dir, "Omon_*.zarr")
    zarr_files = sorted(glob.glob(pattern))
    print(f"Found {len(zarr_files)} wind Zarr files")

    file_sets = []

    for zarr_path in zarr_files:
        basename = os.path.basename(zarr_path)
        if not basename.startswith("Omon_") or not basename.endswith(".zarr"):
            continue
        model_id = basename[len("Omon_"):-len(".zarr")]  # strip prefix/suffix

        so_file = os.path.join(so_dir, f"so_Omon_{model_id}.nc")
        thetao_file = os.path.join(thetao_dir, f"thetao_Omon_{model_id}.nc")

        # determine omip version for wind sources
        omip_version = "omip1" if "omip1" in model_id else "omip2" if "omip2" in model_id else None
        if omip_version == "omip1":
            uas_file = os.path.join(DEFAULT_UAS_DIR, UAS_FILE_OMIP1)
            vas_file = os.path.join(DEFAULT_VAS_DIR, VAS_FILE_OMIP1)
        elif omip_version == "omip2":
            uas_file = os.path.join(DEFAULT_UAS_DIR, UAS_FILE_OMIP2)
            vas_file = os.path.join(DEFAULT_VAS_DIR, VAS_FILE_OMIP2)
        else:
            print(f"⚠ Skipping {model_id}: cannot determine OMIP version")
            continue
            
        if all(os.path.exists(p) for p in [so_file, thetao_file, uas_file, vas_file, zarr_path]):
            file_sets.append((so_file, thetao_file, uas_file, vas_file, zarr_path, model_id))
        else:
            print(f"⚠ Skipping {model_id}: missing files")
    
    print(f"\n✓ Found {len(file_sets)} wind Zarr sets to verify")
    print()
    return file_sets


def verify_all_wind_files(base_dir=DEFAULT_BASE_DIR):
    """Verify all wind-augmented Zarr files."""

    file_sets = discover_wind_file_sets(base_dir)
    if not file_sets:
        print("❌ No wind Zarr file sets found")
        return {'total': 0, 'passed': 0, 'failed': 0, 'results': []}

    summary = {'total': len(file_sets), 'passed': 0, 'failed': 0, 'results': []}

    print("=" * 70)
    print(f"VERIFYING {len(file_sets)} WIND ZARR FILES")
    print("=" * 70)
    print()

    for i, (so_file, thetao_file, uas_file, vas_file, zarr_path, model_id) in enumerate(file_sets, 1):
        print(f"\n{'=' * 70}")
        print(f"[{i}/{len(file_sets)}] {model_id}")
        print(f"{'=' * 70}")
        result = verify_wind_zarr(so_file, thetao_file, uas_file, vas_file, zarr_path, verbose=True)
        result['model_id'] = model_id
        result['files'] = {
            'so': so_file,
            'thetao': thetao_file,
            'uas': uas_file,
            'vas': vas_file,
            'zarr': zarr_path
        }
        summary['results'].append(result)
        if result['all_passed']:
            summary['passed'] += 1
        else:
            summary['failed'] += 1
        print()

    print("\n" + "=" * 70)
    print("OVERALL WIND SUMMARY")
    print("=" * 70)
    print(f"\nTotal wind file sets verified: {summary['total']}")
    print(f"  ✅ Passed: {summary['passed']}")
    print(f"  ❌ Failed: {summary['failed']}")
    if summary['failed'] > 0:
        print("\nFailed wind file sets:")
        for result in summary['results']:
            if not result['all_passed']:
                print(f"  • {result['model_id']}")
                for err in result['errors']:
                    print(f"      - {err}")
    print("=" * 70)
    return summary


def main():
    """Main function for command-line usage."""
    
    # Check if manual mode (4+ arguments) or auto mode (no arguments or just base_dir)
    if len(sys.argv) == 1:
        # Auto mode with default directory (non-wind)
        print("Running in AUTO mode with default directory")
        print(f"Base directory: {DEFAULT_BASE_DIR}\n")
        summary = verify_all_files(DEFAULT_BASE_DIR)
        sys.exit(0 if summary['failed'] == 0 else 1)

    # Wind auto mode: verify wind Zarr files
    if len(sys.argv) >= 2 and sys.argv[1] == "--wind":
        if len(sys.argv) == 2:
            base_dir = DEFAULT_BASE_DIR
        elif len(sys.argv) == 3:
            base_dir = sys.argv[2]
        else:
            print("Usage: python verify_data_consistency.py --wind [base_dir]")
            sys.exit(1)
        print("Running WIND verification")
        print(f"Base directory: {base_dir}\n")
        summary = verify_all_wind_files(base_dir)
        sys.exit(0 if summary['failed'] == 0 else 1)

    if len(sys.argv) == 2:
        # Auto mode with custom base directory (non-wind)
        base_dir = sys.argv[1]
        print(f"Running in AUTO mode")
        print(f"Base directory: {base_dir}\n")
        summary = verify_all_files(base_dir)
        sys.exit(0 if summary['failed'] == 0 else 1)

    if len(sys.argv) >= 5:
        # Manual mode - specific files for non-wind combined products
        print("Running in MANUAL mode\n")
        so_file = sys.argv[1]
        thetao_file = sys.argv[2]
        combined_nc = sys.argv[3]
        zarr_path = sys.argv[4]
        
        # Run verification
        results = verify_files(so_file, thetao_file, combined_nc, zarr_path, verbose=True)
        
        # Exit with appropriate code
        sys.exit(0 if results['all_passed'] else 1)

    print(__doc__)
    print("\nERROR: Invalid arguments")
    print("\nUsage:")
    print("  Auto mode (all files):           python verify_data_consistency.py")
    print("  Auto mode (custom dir):          python verify_data_consistency.py <base_dir>")
    print("  Manual mode (one set):           python verify_data_consistency.py <so> <thetao> <combined> <zarr>")
    print("  Wind Zarr auto mode:             python verify_data_consistency.py --wind [base_dir]")
    sys.exit(1)


if __name__ == "__main__":
    main()
