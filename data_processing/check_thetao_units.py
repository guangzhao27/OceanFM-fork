#!/usr/bin/env python3
"""
Check all thetao NetCDF files to identify which ones use Kelvin units.

This script scans all thetao files in a directory and checks:
1. The 'units' attribute of the thetao variable
2. The actual data values to infer if they're in Kelvin (typically 270-310K) 
   or Celsius (typically -2 to 40°C)

Output:
- CSV file with results
- Summary report
"""

import xarray as xr
import numpy as np
import os
import sys
from pathlib import Path
import pandas as pd
from datetime import datetime


def check_thetao_units(file_path):
    """
    Check the units of thetao variable in a NetCDF file.
    
    Args:
        file_path: Path to NetCDF file
        
    Returns:
        dict with file info and unit detection results
    """
    result = {
        'filename': os.path.basename(file_path),
        'filepath': file_path,
        'units_attr': None,
        'min_value': None,
        'max_value': None,
        'mean_value': None,
        'inferred_unit': None,
        'confidence': None,
        'status': 'unknown',
        'error': None
    }
    
    try:
        # Open dataset
        ds = xr.open_dataset(file_path)
        
        # Check if thetao variable exists
        if 'thetao' not in ds.variables:
            result['status'] = 'missing_variable'
            result['error'] = 'thetao variable not found'
            ds.close()
            return result
        
        # Get units attribute
        if hasattr(ds['thetao'], 'units'):
            result['units_attr'] = ds['thetao'].units
        
        # Sample data to check values (take first time step to save memory)
        thetao_sample = ds['thetao'].isel(time=0).values
        
        # Calculate statistics on valid (non-NaN) values
        valid_data = thetao_sample[~np.isnan(thetao_sample)]
        
        if len(valid_data) > 0:
            result['min_value'] = float(np.min(valid_data))
            result['max_value'] = float(np.max(valid_data))
            result['mean_value'] = float(np.mean(valid_data))
            
            # Infer units based on typical ranges
            # Kelvin: typically 270-310K (ocean temps)
            # Celsius: typically -2 to 40°C
            
            # Key insight: If min_value > 100, it's definitely Kelvin
            # Ocean temperatures in Celsius are typically -2 to 40°C
            # Ocean temperatures in Kelvin are typically 270-310K
            
            if result['min_value'] > 100:
                # Definitely Kelvin (no ocean temperature in Celsius is > 100)
                result['inferred_unit'] = 'Kelvin'
                result['confidence'] = 'high'
            elif result['min_value'] > -10 and result['max_value'] < 50:
                # Likely Celsius
                result['inferred_unit'] = 'Celsius'
                result['confidence'] = 'high'
            else:
                # Ambiguous
                result['inferred_unit'] = 'unknown'
                result['confidence'] = 'low'
            
            # Check if units attribute matches inference
            # IMPORTANT: Prioritize data values over metadata because some files
            # have incorrect metadata (claim degC but contain Kelvin values)
            if result['inferred_unit'] == 'Kelvin':
                result['status'] = 'kelvin'
                if result['units_attr']:
                    units_lower = result['units_attr'].lower()
                    if 'c' in units_lower or 'celsius' in units_lower or 'degc' in units_lower:
                        result['status'] = 'kelvin_mislabeled'  # Data is Kelvin but metadata says Celsius!
            elif result['inferred_unit'] == 'Celsius':
                result['status'] = 'celsius'
            else:
                result['status'] = 'unknown'
        
        ds.close()
        
    except Exception as e:
        result['status'] = 'error'
        result['error'] = str(e)
    
    return result


def check_directory(input_dir, output_csv=None, output_summary=None):
    """
    Check all thetao NetCDF files in a directory.
    
    Args:
        input_dir: Directory containing thetao NetCDF files
        output_csv: Path to output CSV file (optional)
        output_summary: Path to output summary text file (optional)
    """
    input_path = Path(input_dir)
    
    if not input_path.exists():
        print(f"ERROR: Directory not found: {input_dir}")
        return
    
    # Find all thetao NetCDF files
    nc_files = sorted(input_path.glob("thetao_*.nc"))
    
    if not nc_files:
        print(f"No thetao_*.nc files found in {input_dir}")
        return
    
    print(f"Found {len(nc_files)} thetao files")
    print(f"Checking units for each file...\n")
    
    results = []
    kelvin_files = []
    kelvin_mislabeled_files = []
    celsius_files = []
    unknown_files = []
    error_files = []
    
    for i, nc_file in enumerate(nc_files, 1):
        print(f"[{i}/{len(nc_files)}] Checking: {nc_file.name}", end=" ... ")
        
        result = check_thetao_units(str(nc_file))
        results.append(result)
        
        if result['status'] == 'kelvin':
            kelvin_files.append(result)
            print(f"✓ KELVIN (range: {result['min_value']:.2f} - {result['max_value']:.2f})")
        elif result['status'] == 'kelvin_mislabeled':
            kelvin_mislabeled_files.append(result)
            print(f"⚠ KELVIN but mislabeled as {result['units_attr']} (range: {result['min_value']:.2f} - {result['max_value']:.2f})")
        elif result['status'] == 'celsius':
            celsius_files.append(result)
            print(f"✓ Celsius (range: {result['min_value']:.2f} - {result['max_value']:.2f})")
        elif result['status'] == 'error':
            error_files.append(result)
            print(f"✗ ERROR: {result['error']}")
        else:
            unknown_files.append(result)
            print(f"? Unknown (range: {result.get('min_value', 'N/A')} - {result.get('max_value', 'N/A')})")
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    # Save to CSV if requested
    if output_csv:
        df.to_csv(output_csv, index=False)
        print(f"\n✓ Results saved to: {output_csv}")
    
    # Print summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Total files checked: {len(nc_files)}")
    print(f"  Kelvin units (correct metadata): {len(kelvin_files)}")
    print(f"  Kelvin units (MISLABELED as Celsius): {len(kelvin_mislabeled_files)}")
    print(f"  Celsius units: {len(celsius_files)}")
    print(f"  Unknown units: {len(unknown_files)}")
    print(f"  Errors: {len(error_files)}")
    
    # List Kelvin files (including mislabeled)
    all_kelvin = kelvin_files + kelvin_mislabeled_files
    if all_kelvin:
        print("\n" + "="*70)
        print("FILES IN KELVIN:")
        print("="*70)
        for f in all_kelvin:
            mislabeled = " (MISLABELED!)" if f['status'] == 'kelvin_mislabeled' else ""
            print(f"  {f['filename']}{mislabeled}")
            print(f"    Units attr: {f['units_attr']}")
            print(f"    Range: {f['min_value']:.2f} - {f['max_value']:.2f} K")
            print(f"    Mean: {f['mean_value']:.2f} K")
    
    # Save summary to file if requested
    if output_summary:
        with open(output_summary, 'w') as f:
            f.write("="*70 + "\n")
            f.write(f"THETAO Units Check - {datetime.now()}\n")
            f.write("="*70 + "\n\n")
            f.write(f"Total files checked: {len(nc_files)}\n")
            f.write(f"  Kelvin units (correct metadata): {len(kelvin_files)}\n")
            f.write(f"  Kelvin units (MISLABELED as Celsius): {len(kelvin_mislabeled_files)}\n")
            f.write(f"  Celsius units: {len(celsius_files)}\n")
            f.write(f"  Unknown units: {len(unknown_files)}\n")
            f.write(f"  Errors: {len(error_files)}\n\n")
            
            all_kelvin = kelvin_files + kelvin_mislabeled_files
            if all_kelvin:
                f.write("="*70 + "\n")
                f.write("FILES IN KELVIN:\n")
                f.write("="*70 + "\n")
                for result in all_kelvin:
                    mislabeled = " (MISLABELED!)" if result['status'] == 'kelvin_mislabeled' else ""
                    f.write(f"\n{result['filename']}{mislabeled}\n")
                    f.write(f"  Units attr: {result['units_attr']}\n")
                    f.write(f"  Range: {result['min_value']:.2f} - {result['max_value']:.2f} K\n")
                    f.write(f"  Mean: {result['mean_value']:.2f} K\n")
        
        print(f"\n✓ Summary saved to: {output_summary}")
    
    return df


def main():
    """Main function for command-line usage."""
    if len(sys.argv) < 2:
        print(__doc__)
        print("\nUsage:")
        print(f"  {sys.argv[0]} <directory> [output_csv] [output_summary]")
        print("\nExample:")
        print(f"  {sys.argv[0]} /global/cfs/cdirs/m4259/OFM/OMIP_new/thetao")
        print(f"  {sys.argv[0]} /path/to/thetao results.csv summary.txt")
        sys.exit(1)
    
    input_dir = sys.argv[1]
    output_csv = sys.argv[2] if len(sys.argv) > 2 else None
    output_summary = sys.argv[3] if len(sys.argv) > 3 else None
    
    # Use default output names if not provided
    if output_csv is None:
        output_csv = "thetao_units_check.csv"
    if output_summary is None:
        output_summary = "thetao_units_summary.txt"
    
    df = check_directory(input_dir, output_csv, output_summary)


if __name__ == "__main__":
    main()
