import xarray as xr
import glob
import os
from pathlib import Path

def summarize_dataset(ds):
    """Compute mean and std for each variable in a single dataset."""
    mean_dict = {}
    std_dict = {}

    for var_name, da in ds.data_vars.items():
        dims = da.dims
        if "time" not in dims:
            continue  
        # 4D variables: (time, depth/lev, lat, lon)
        if ("depth" in dims or "lev" in dims) and ("lat" in dims) and ("lon" in dims):
            # reduce over time, lat, lon → keep depth/lev
            mean_da = da.mean(dim=["time", "lat", "lon"])
            std_da  = da.std(dim=["time", "lat", "lon"])

        # 3D variables: (time, lat, lon)
        elif ("lat" in dims) and ("lon" in dims):
            # scalar mean and std
            mean_da = da.mean(dim=["time", "lat", "lon"])
            std_da  = da.std(dim=["time", "lat", "lon"])

        else:
            # skip non-spatial variables (bounds, coordinates)
            continue

        mean_dict[f"{var_name}_mean"] = mean_da
        std_dict[f"{var_name}_std"] = std_da

    # build output Dataset
    summary_ds = xr.Dataset({**mean_dict, **std_dict})
    return summary_ds


def process_all_zarr_files(zarr_dir, output_path=None):
    """
    Process all zarr files in a directory and compute averaged statistics.
    
    Parameters
    ----------
    zarr_dir : str
        Directory containing zarr files
    output_path : str, optional
        Path to save the output netCDF file
        
    Returns
    -------
    xr.Dataset
        Dataset containing averaged mean and std across all zarr files
    """
    
    # Find all zarr directories
    zarr_pattern = os.path.join(zarr_dir, "*.zarr")
    zarr_files = sorted(glob.glob(zarr_pattern))
    
    print(f"Found {len(zarr_files)} zarr files in {zarr_dir}")
    
    if len(zarr_files) == 0:
        raise ValueError(f"No zarr files found in {zarr_dir}")
    
    # Process each zarr file and collect statistics
    all_summaries = []
    
    for i, zarr_path in enumerate(zarr_files):
        zarr_name = os.path.basename(zarr_path)
        print(f"[{i+1}/{len(zarr_files)}] Processing {zarr_name}...")
        
        try:
            # Open zarr file
            ds = xr.open_zarr(zarr_path, decode_times=False)
            
            # Compute summary statistics for this file
            summary = summarize_dataset(ds)
            all_summaries.append(summary)
            
            # Close dataset
            ds.close()
            
        except Exception as e:
            print(f"  ⚠ Error processing {zarr_name}: {e}")
            continue
    
    print(f"\nSuccessfully processed {len(all_summaries)} zarr files")
    
    if len(all_summaries) == 0:
        raise ValueError("No zarr files were successfully processed")
    
    # Combine all summaries and compute average
    print("\nComputing averaged statistics across all files...")
    
    # Concatenate all summaries along a new dimension
    combined = xr.concat(all_summaries, dim='file')
    
    # Compute mean across files for each statistic
    final_stats = {}
    
    for var_name in combined.data_vars:
        # Average the statistics across all files
        final_stats[var_name] = combined[var_name].mean(dim='file')
    
    # Create final dataset
    final_ds = xr.Dataset(final_stats)
    
    # Add metadata
    final_ds.attrs['description'] = f'Averaged statistics from {len(all_summaries)} zarr files'
    final_ds.attrs['source_directory'] = zarr_dir
    final_ds.attrs['num_files'] = len(all_summaries)
    
    # Save to file if output path provided
    if output_path:
        print(f"\nSaving to {output_path}...")
        final_ds.to_netcdf(output_path)
        print("✓ Saved successfully")
    
    return final_ds


# --- USAGE EXAMPLE ---

# Specify the directory containing zarr files
zarr_directory = "/global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files_with_wind"

# Process all zarr files and compute averaged statistics
averaged_stats = process_all_zarr_files(
    zarr_dir=zarr_directory,
    output_path="/pscratch/sd/g/gzhao27/OFM/data/averaged_summary_statistics.nc"
)

# save 2d and 3d land mask
import xarray as xr
path = '''
/global/cfs/cdirs/m4259/mapping_files_cmip/updated_land_mask_20260112.nc
'''.strip()
ds = xr.open_dataset(path)
ds = ds.drop_vars([v for v in ds.data_vars if v != "updated_land_mask"])
ds = ds.rename({"updated_land_mask": "land_mask"})
ds.to_netcdf('/global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files_with_wind/3d_land_mask.nc')
ds_top = ds.isel(depth=0)
ds_top = ds_top.drop_vars("depth")
ds_top.to_netcdf('/global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files_with_wind/2d_land_mask.nc')

ds.close()


