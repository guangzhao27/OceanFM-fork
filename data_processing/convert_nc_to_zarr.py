#!/usr/bin/env python3
"""
Convert NetCDF file to Zarr format with optimized chunking.

This script converts a NetCDF file to Zarr format using optimized chunking
strategies and consolidated metadata for better I/O performance.

Default chunking strategy: {'time': 1, 'depth': -1, 'lat': -1, 'lon': -1}
This ensures each timestep is in a separate chunk, optimal for reading
full timesteps one at a time (common in training/inference workflows).

Usage:
    python convert_nc_to_zarr.py <input_nc_file> <output_zarr_path> [options]

Examples:
    # Use default optimal chunking (time=1)
    python convert_nc_to_zarr.py input.nc output.zarr
    
    # Use automatic chunking
    python convert_nc_to_zarr.py input.nc output.zarr --chunks auto
    
    # Custom chunking
    python convert_nc_to_zarr.py input.nc output.zarr --chunks time=10,depth=10,lat=90,lon=180
    
    # Overwrite existing
    python convert_nc_to_zarr.py input.nc output.zarr --overwrite
"""

import sys
import os
import shutil
import warnings
import xarray as xr
import time


def convert_nc_to_zarr(nc_file, zarr_path, chunks=None, consolidated=True, 
                       overwrite=False, verbose=True):
    """
    Convert NetCDF file to Zarr format.
    
    Parameters
    ----------
    nc_file : str
        Path to input NetCDF file
    zarr_path : str
        Path to output Zarr directory
    chunks : dict or None, default=None
        Chunking strategy. If None, uses optimal chunking {'time': 1, 'depth': -1, 'lat': -1, 'lon': -1}
        for reading full timesteps. Set to 'auto' for automatic chunking,
        or provide custom dict like {'time': 10, 'depth': 10, 'lat': 90, 'lon': 180}
    consolidated : bool, default=True
        Whether to write consolidated metadata for faster access
    overwrite : bool, default=False
        Whether to overwrite existing Zarr store
    verbose : bool, default=True
        Whether to print progress messages
    
    Returns
    -------
    bool
        True if conversion successful, False otherwise
    """
    
    # Default chunking optimized for reading full timesteps
    if chunks is None:
        chunks = {'time': 1, 'depth': -1, 'lat': -1, 'lon': -1}
    # Suppress chunk alignment warnings
    warnings.filterwarnings('ignore', message='.*chunks separate.*')
    
    start_time = time.time()
    
    try:
        # Check if input file exists
        if not os.path.exists(nc_file):
            if verbose:
                print(f"ERROR: Input file not found: {nc_file}")
            return False
        
        # Check if output already exists
        if os.path.exists(zarr_path):
            if overwrite:
                if verbose:
                    print(f"Removing existing Zarr store: {zarr_path}")
                shutil.rmtree(zarr_path)
            else:
                if verbose:
                    print(f"WARNING: Zarr already exists, skipping: {zarr_path}")
                return True
        
        if verbose:
            print(f"Converting: {nc_file}")
            print(f"       to: {zarr_path}")
            print(f"Chunking strategy: {chunks}")
        
        # Open the NetCDF file with specified chunking
        ds = xr.open_dataset(nc_file, chunks=chunks)
        
        if verbose:
            print(f"Dataset info:")
            print(f"  Dimensions: {dict(ds.dims)}")
            print(f"  Variables: {list(ds.data_vars)}")
            print(f"  Size: {ds.nbytes / (1024**3):.2f} GB")
        
        # Convert to Zarr
        write_start = time.time()
        ds.to_zarr(zarr_path, mode='w', consolidated=consolidated)
        write_time = time.time() - write_start
        
        # Clean up
        ds.close()
        
        # Get output size
        zarr_size = sum(
            os.path.getsize(os.path.join(root, f))
            for root, dirs, files in os.walk(zarr_path)
            for f in files
        )
        
        total_time = time.time() - start_time
        
        if verbose:
            print(f"✓ Conversion successful!")
            print(f"  Write time: {write_time:.2f}s")
            print(f"  Total time: {total_time:.2f}s")
            print(f"  Output size: {zarr_size / (1024**3):.2f} GB")
        
        return True
        
    except Exception as e:
        if verbose:
            print(f"✗ Conversion failed: {str(e)}")
        
        # Clean up partial zarr if it exists
        if os.path.exists(zarr_path):
            shutil.rmtree(zarr_path)
        
        return False


def main():
    """Main function for command-line usage."""
    
    if len(sys.argv) < 3:
        print(__doc__)
        print("\nERROR: Missing required arguments")
        print("Usage: python convert_nc_to_zarr.py <input_nc_file> <output_zarr_path>")
        sys.exit(1)
    
    nc_file = sys.argv[1]
    zarr_path = sys.argv[2]
    
    # Optional arguments
    overwrite = '--overwrite' in sys.argv or '-f' in sys.argv
    quiet = '--quiet' in sys.argv or '-q' in sys.argv
    
    # Chunking strategy
    chunks = None  # Use default optimal chunking
    if '--chunks' in sys.argv:
        chunks_idx = sys.argv.index('--chunks')
        if chunks_idx + 1 < len(sys.argv):
            chunk_str = sys.argv[chunks_idx + 1]
            if chunk_str.lower() == 'auto':
                chunks = 'auto'
            else:
                # Parse chunk specification
                # Example: --chunks time=1,depth=-1,lat=-1,lon=-1
                chunks = {}
                for pair in chunk_str.split(','):
                    key, val = pair.split('=')
                    chunks[key.strip()] = int(val.strip())
    
    success = convert_nc_to_zarr(
        nc_file, 
        zarr_path, 
        chunks=chunks,
        overwrite=overwrite,
        verbose=not quiet
    )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
