#!/bin/bash

source ~/anaconda3/etc/profile.d/conda.sh
conda activate OFM

python -c "import xarray as xr
path = '''
/global/cfs/cdirs/m4259/mapping_files_cmip/updated_land_mask_20260112.nc
'''.strip()
ds = xr.open_dataset(path)
ds = ds.drop_vars([v for v in ds.data_vars if v != 'updated_land_mask'])
ds = ds.rename({'updated_land_mask': 'land_mask'})
ds.to_netcdf('/global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files_with_wind/3d_land_mask.nc')
ds_top = ds.isel(depth=0)
ds_top = ds_top.drop_vars('depth')
ds_top.to_netcdf('/global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files_with_wind/2d_land_mask.nc')

ds.close()"

python /pscratch/sd/g/gzhao27/OFM/data_processing/check_mask_validity.py /global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files_with_wind --pattern "*.zarr" --mask_path /global/cfs/cdirs/m4259/OFM/OMIP_new/zarr_files_with_wind/3d_land_mask.nc