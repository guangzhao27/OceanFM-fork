#!/bin/bash
#SBATCH --qos=regular
# Each year moves ~2.5 TB of GLORYS 3D data (read+write), decompression-bound at
# ~90-100 s/day => ~9-10 h/year. regular qos allows up to 48 h; 16 h gives margin.
#SBATCH --time=16:00:00
#SBATCH --constraint=cpu
#SBATCH --account=m4259
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=1993-2022
#SBATCH --job-name=build_era5_glorys_zarr
#SBATCH --output=logs/build_era5_glorys_%a.out
#SBATCH --error=logs/build_era5_glorys_%a.err

# Build one ERA5+GLORYS yearly zarr per SLURM array task.
#
# Submit all years (1993-2022) at once:
#   mkdir -p logs
#   sbatch scripts/NERSC/submit_build_era5_glorys_zarrs.sh
#
# Submit a single year (e.g. 2019 only):
#   sbatch --array=2019 scripts/NERSC/submit_build_era5_glorys_zarrs.sh
#
# Submit a custom range (e.g. 2000-2010):
#   sbatch --array=2000-2010 scripts/NERSC/submit_build_era5_glorys_zarrs.sh

set -euo pipefail

YEAR=${SLURM_ARRAY_TASK_ID}

cd /pscratch/sd/g/gzhao27/OFM
# Disable nounset around conda: conda's deactivate hooks reference unset
# vars (e.g. CONDA_BACKUP_CXX) and would abort under `set -u`.
set +u
source /pscratch/sd/g/gzhao27/anaconda3/etc/profile.d/conda.sh
conda activate /pscratch/sd/g/gzhao27/conda/OFM_py311_zarr3
set -u

GLORYS_ROOT="/global/cfs/cdirs/m4259/GLORYS/GLOBAL_MULTIYEAR_PHY_001_030/cmems_mod_glo_phy_my_0.083deg_P1D-m_202311"
ERA5_ROOT="/pscratch/sd/a/anolan/OFM-ERA5_remapping/netcdf"
# OUTPUT_DIR can be overridden at submit time, e.g. for a pscratch pilot:
#   OUTPUT_DIR=/pscratch/sd/g/gzhao27/OFM/ERA5_GLORY_pilot \
#     sbatch --export=ALL --array=1993-1994 scripts/NERSC/submit_build_era5_glorys_zarrs.sh
OUTPUT_DIR="${OUTPUT_DIR:-/global/cfs/cdirs/m4259/OFM/ERA5_GLORY}"

ZARR_OUT="${OUTPUT_DIR}/era5_glorys_${YEAR}.zarr"
STATS_OUT="${OUTPUT_DIR}/era5_glorys_${YEAR}_stats.nc"

echo "========================================"
echo "Building ERA5+GLORYS zarr for year ${YEAR}"
echo "Job ID  : ${SLURM_JOB_ID}, Array task: ${SLURM_ARRAY_TASK_ID}"
echo "Node    : $(hostname)"
echo "Output  : ${ZARR_OUT}"
echo "========================================"

# Skip if zarr already exists and appears complete (report present + zarr.json present)
REPORT="${OUTPUT_DIR}/era5_glorys_${YEAR}_report.json"
if [ -f "${REPORT}" ] && [ -f "${ZARR_OUT}/zarr.json" ]; then
    # Quick sanity: check used_days == expected_days in the report
    USED=$(python3 -c "import json; d=json.load(open('${REPORT}')); print(d['used_days'])" 2>/dev/null || echo 0)
    EXPECTED=$(python3 -c "import json; d=json.load(open('${REPORT}')); print(d['expected_days'])" 2>/dev/null || echo 1)
    if [ "${USED}" = "${EXPECTED}" ] && [ "${USED}" -gt 300 ]; then
        echo "[SKIP] Year ${YEAR} zarr already complete (${USED}/${EXPECTED} days). Exiting."
        exit 0
    fi
    echo "[WARN] Year ${YEAR} report shows ${USED}/${EXPECTED} days — regenerating."
fi

python3 data_processing/build_era5_glorys_yearly_zarr_v2.py \
    --year "${YEAR}" \
    --glorys_root "${GLORYS_ROOT}" \
    --era5_root "${ERA5_ROOT}" \
    --output_dir "${OUTPUT_DIR}" \
    --output_name "era5_glorys_${YEAR}.zarr" \
    --stats_name "era5_glorys_${YEAR}_stats.nc" \
    --overwrite

EXIT_CODE=$?

if [ ${EXIT_CODE} -eq 0 ]; then
    echo "========================================"
    echo "Year ${YEAR}: zarr built successfully"
    echo "========================================"
else
    echo "========================================"
    echo "Year ${YEAR}: FAILED (exit code ${EXIT_CODE})"
    echo "========================================"
    exit ${EXIT_CODE}
fi
