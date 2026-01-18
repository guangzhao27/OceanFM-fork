# 01-11-2026, 
Final dataset list:

2d, 3d, mask position:




The thetao and so time maps to each other model list:
/global/cfs/cdirs/m4259/OFM/OMIP_new/combined/Omon_CanESM5_omip1_r1i1p2f1_180x360_170001-200912.nc
/global/cfs/cdirs/m4259/OFM/OMIP_new/combined/Omon_CAS-ESM2-0_omip1_r1i1p1f1_180x360_000101-037212.nc
/global/cfs/cdirs/m4259/OFM/OMIP_new/combined/Omon_CESM2_omip1_r1i1p1f1_180x360_000101-031012.nc
/global/cfs/cdirs/m4259/OFM/OMIP_new/combined/Omon_CESM2_omip2_r1i1p1f1_180x360_000101-036612.nc
/global/cfs/cdirs/m4259/OFM/OMIP_new/combined/Omon_CMCC-CM2-SR5_omip1_r1i1p1f1_180x360_163801-200912.nc
/global/cfs/cdirs/m4259/OFM/OMIP_new/combined/Omon_CMCC-CM2-SR5_omip2_r1i1p1f1_180x360_165301-201812.nc
/global/cfs/cdirs/m4259/OFM/OMIP_new/combined/Omon_CMCC-ESM2_omip1_r1i1p1f1_180x360_170001-200912.nc
/global/cfs/cdirs/m4259/OFM/OMIP_new/combined/Omon_CNRM-CM6-1_omip2_r1i1p1f2_180x360_165301-201812.nc
/global/cfs/cdirs/m4259/OFM/OMIP_new/combined/Omon_CNRM-ESM2-1_omip1_r1i1p1f2_180x360_170001-200912.nc
/global/cfs/cdirs/m4259/OFM/OMIP_new/combined/Omon_EC-Earth3_omip1_r1i1p1f1_180x360_163801-200912.nc
/global/cfs/cdirs/m4259/OFM/OMIP_new/combined/Omon_EC-Earth3_omip2_r1i1p1f1_180x360_165301-201812.nc
/global/cfs/cdirs/m4259/OFM/OMIP_new/combined/Omon_FGOALS-f3-H_omip2_r1i1p1f1_180x360_195801-201812.nc
/global/cfs/cdirs/m4259/OFM/OMIP_new/combined/Omon_FGOALS-f3-L_omip1_r1i1p1f1_180x360_163801-200912.nc
/global/cfs/cdirs/m4259/OFM/OMIP_new/combined/Omon_FGOALS-f3-L_omip2_r1i1p1f1_180x360_165301-201812.nc
/global/cfs/cdirs/m4259/OFM/OMIP_new/combined/Omon_FIO-ESM-2-0_omip1_r1i1p1f1_180x360_000101-031012.nc
/global/cfs/cdirs/m4259/OFM/OMIP_new/combined/Omon_MIROC-ES2L_omip1_r1i1p1f2_180x360_170001-189912.nc
/global/cfs/cdirs/m4259/OFM/OMIP_new/combined/Omon_MIROC6_omip1_r1i1p1f1_180x360_170001-200912.nc
/global/cfs/cdirs/m4259/OFM/OMIP_new/combined/Omon_MIROC6_omip1_r2i1p1f1_180x360_169801-200912.nc
/global/cfs/cdirs/m4259/OFM/OMIP_new/combined/Omon_MIROC6_omip2_r1i1p1f1_180x360_165301-201812.nc
/global/cfs/cdirs/m4259/OFM/OMIP_new/combined/Omon_MIROC6_omip2_r2i1p1f1_180x360_169801-200912.nc
/global/cfs/cdirs/m4259/OFM/OMIP_new/combined/Omon_TaiESM1-TIMCOM_omip1_r1i1p1f1_180x360_000101-037303.nc
/global/cfs/cdirs/m4259/OFM/OMIP_new/combined/Omon_TaiESM1-TIMCOM_omip2_r1i1p1f1_180x360_000101-036703.nc
/global/cfs/cdirs/m4259/OFM/OMIP_new/combined/Omon_TaiESM1-TIMCOM2_omip1_r1i1p1f1_180x360_000101-037212.nc
/global/cfs/cdirs/m4259/OFM/OMIP_new/combined/Omon_TaiESM1-TIMCOM2_omip2_r1i1p1f1_180x360_000101-036612.nc

usa and vas correponding to omip1 and omip2

omip1: uas_Omon_NCEP_omip1_180x360_194801-200912.nc  744
omip2: uas_Omon_JRAv13_omip2_180x360_195801-201812.nc. 732

Not interger multiplication models:
  • MIROC-ES2L_omip1_r1i1p1f2_180x360_170001-189912
      - Combined time length (2400) is not an integer multiple of UAS time length (744) for omip1
  • MIROC6_omip1_r2i1p1f1_180x360_169801-200912
      - Combined time length (3744) is not an integer multiple of UAS time length (744) for omip1
  • MIROC6_omip2_r2i1p1f1_180x360_169801-200912
      - Combined time length (3744) is not an integer multiple of UAS time length (732) for omip2


Omon_MIROC6_omip1_r2i1p1f1_180x360_169801-200912.zarr
Omon_MIROC6_omip2_r2i1p1f1_180x360_169801-200912.zarr
Omon_MIROC-ES2L_omip1_r1i1p1f2_180x360_170001-189912.zarr