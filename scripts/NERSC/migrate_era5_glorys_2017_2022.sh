#!/bin/bash
#SBATCH -A m4259
#SBATCH -q xfer
#SBATCH -t 24:00:00
#SBATCH -J migrate_era5_glorys_2017_2022
#SBATCH -o logs/migrate_era5_glorys_2017_2022_%j.out
#SBATCH -e logs/migrate_era5_glorys_2017_2022_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=gzhao@bnl.gov
#
# Remaining years for the pscratch -> CFS migration (see migrate_era5_glorys_to_cfs.sh,
# job 55716413, which hit its 24h time limit partway through the 2017 rsync — 2017 was
# left half-copied on CFS: 3819/7326 files, ~258/724 GB).
#
# This script just rsyncs (no delete). Verification + source deletion is handled
# separately and correctly by verify_and_cleanup_era5_glorys.sh (file-level compare,
# not the directory-size-polluted `du --apparent-size` used by the original migrate
# script). Run that script after this one completes.
#
# Submit with:  sbatch scripts/NERSC/migrate_era5_glorys_2017_2022.sh

set -uo pipefail

SRC="/pscratch/sd/g/gzhao27/OFM/ERA5_GLORY"
DST="/global/cfs/cdirs/m4259/OFM/ERA5_GLORY"

echo "=== ERA5+GLORYS migration pscratch -> CFS (2017-2022) ==="
echo "SRC: $SRC"
echo "DST: $DST"
echo "start: $(date)"
mkdir -p "$DST"

FAILED=()
for YEAR in $(seq 2017 2022); do
    ZARR="era5_glorys_${YEAR}.zarr"
    echo
    echo "----- YEAR ${YEAR} -----  $(date)"

    if [[ ! -d "${SRC}/${ZARR}" ]]; then
        echo "  [skip] ${SRC}/${ZARR} not a real dir (missing or symlink)"
        continue
    fi

    # --delete so a stale partial dest (e.g. 2017's half-copy) is reconciled, not just topped up
    rsync -rlt --delete --info=progress2 "${SRC}/${ZARR}" "${DST}/" || { echo "  [FAIL rsync zarr] ${YEAR}"; FAILED+=("$YEAR"); continue; }
    for SIDE in "era5_glorys_${YEAR}_report.json" "era5_glorys_${YEAR}_stats.nc"; do
        [[ -f "${SRC}/${SIDE}" ]] && rsync -rlt "${SRC}/${SIDE}" "${DST}/"
    done

    SRC_N=$(find "${SRC}/${ZARR}" -type f | wc -l)
    DST_N=$(find "${DST}/${ZARR}" -type f | wc -l)
    SRC_B=$(find "${SRC}/${ZARR}" -type f -printf '%s\n' | awk '{s+=$1} END{print s+0}')
    DST_B=$(find "${DST}/${ZARR}" -type f -printf '%s\n' | awk '{s+=$1} END{print s+0}')
    echo "  file-level check: files src=${SRC_N} dst=${DST_N} | bytes src=${SRC_B} dst=${DST_B}"

    if [[ "$SRC_N" == "$DST_N" && "$SRC_B" == "$DST_B" && "$SRC_N" -gt 0 ]]; then
        echo "  [ok] rsync verified for ${YEAR} (source NOT deleted here — run verify_and_cleanup_era5_glorys.sh)"
    else
        echo "  [FAIL] ${YEAR} mismatch after rsync — needs investigation"
        FAILED+=("$YEAR")
    fi
done

echo
echo "=== done: $(date) ==="
if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "FAILED years: ${FAILED[*]}"
    exit 1
fi
echo "All years 2017-2022 copied and file-level verified on CFS."
