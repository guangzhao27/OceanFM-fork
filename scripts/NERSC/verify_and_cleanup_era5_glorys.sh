#!/bin/bash
#SBATCH -A m4259
#SBATCH -q xfer
#SBATCH -t 06:00:00
#SBATCH -J verify_era5_glorys
#SBATCH -o logs/verify_era5_glorys_%j.out
#SBATCH -e logs/verify_era5_glorys_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=gzhao@bnl.gov
#
# Companion to migrate_era5_glorys_to_cfs.sh. The migrate job's own verify used
# `du --apparent-size` which includes DIRECTORY sizes — those differ by a constant
# ~80 KiB/year across Lustre(pscratch) vs GPFS(CFS) and produced false FAILs, so no
# source got deleted (safe). This does a correct FILE-LEVEL verify (regular files
# only: count + byte sum) and deletes the pscratch source once CFS matches.
#
# Run AFTER the copy is complete (rsync already re-run to fill any wall-truncated
# years). Safe to re-run; only deletes years whose CFS copy matches byte-for-byte.
#
# Submit with:  sbatch scripts/NERSC/verify_and_cleanup_era5_glorys.sh

set -uo pipefail

SRC="/pscratch/sd/g/gzhao27/OFM/ERA5_GLORY"
DST="/global/cfs/cdirs/m4259/OFM/ERA5_GLORY"

echo "=== ERA5+GLORYS verify + cleanup (file-level) ==="
echo "start: $(date)"

file_bytes() { find "$1" -type f -printf '%s\n' 2>/dev/null | awk '{s+=$1} END{print s+0}'; }
file_count() { find "$1" -type f 2>/dev/null | wc -l; }

KEPT=()
for YEAR in $(seq 2000 2022); do
    ZARR="era5_glorys_${YEAR}.zarr"
    echo
    echo "----- YEAR ${YEAR} -----"

    if [[ ! -d "${SRC}/${ZARR}" ]]; then
        echo "  [skip] source already gone (cleaned) or symlink"
        continue
    fi
    if [[ ! -d "${DST}/${ZARR}" ]]; then
        echo "  [WARN] CFS copy missing — NOT yet migrated; source kept"
        KEPT+=("$YEAR")
        continue
    fi

    SRC_N=$(file_count "${SRC}/${ZARR}"); DST_N=$(file_count "${DST}/${ZARR}")
    SRC_B=$(file_bytes "${SRC}/${ZARR}"); DST_B=$(file_bytes "${DST}/${ZARR}")
    echo "  files src=${SRC_N} dst=${DST_N} | bytes src=${SRC_B} dst=${DST_B}"

    if [[ "$SRC_N" == "$DST_N" && "$SRC_B" == "$DST_B" && "$SRC_N" -gt 0 ]]; then
        echo "  [ok] file-level match -> deleting source"
        rm -rf "${SRC}/${ZARR}"
        rm -f  "${SRC}/era5_glorys_${YEAR}_report.json" "${SRC}/era5_glorys_${YEAR}_stats.nc"
    else
        echo "  [KEEP] mismatch — source kept for inspection"
        KEPT+=("$YEAR")
    fi
done

echo
echo "=== done: $(date) ==="
if [[ ${#KEPT[@]} -gt 0 ]]; then
    echo "Years still needing attention (not deleted): ${KEPT[*]}"
else
    echo "All years 2000-2022 verified on CFS and removed from pscratch."
fi
