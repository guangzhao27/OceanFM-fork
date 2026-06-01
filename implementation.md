# GLORYS DataLoader Optimization Implementation Plan

## 1. Goal
Reduce GLORYS DataLoader batch latency during training by removing the dominant CPU bottleneck in per-sample spatial coarsening.

## 2. Problem Statement
Training stalls on DataLoader iteration because `GlorysFileSequenceDataset.__getitem__()` performs expensive per-variable coarsening for every sample:
- Raw read: `4320 x 2041`
- Block reshape: `(170, 12, 360, 12)`
- `np.nanmean(axis=(1,3))`
- Repeated across variables and time window

Observed behavior:
- Minimal config (1 variable): about 1 second per sample
- Full config (11 variables): about 11 seconds per sample (approx linear scaling)
- At batch size 16: about 177 seconds per batch (estimated)

## 3. Diagnostic Work Completed
- Built and ran profiling harness (`scripts/profile_glorys_loader.py`)
- Built instrumented dataset (`src/data/glorys_dataset_instrumented.py`)
- Verified dataset/mask files load correctly
- Identified class-singleton side effects in instrumented approach
- Simplified profiler to avoid singleton reset issues
- Confirmed bottleneck is coarsening cost in data path, not model step

## 4. Root Cause
Primary bottleneck: per-variable, per-sample, CPU-bound spatial coarsening in:
- `GlorysFileSequenceDataset._coarsen_2d`
- `GlorysFileSequenceDataset._coarsen_3d`

Secondary contributors:
- Repeated slicing across history/horizon windows
- High variable count (7x2D + 4x3D)
- `num_workers=0` (intentional for xarray stability) limits parallel load overlap

## 5. Solution Options (Ranked)

### Option 1 (Recommended): Pre-coarsen GLORYS to Zarr
Expected speedup: about 10x  
Effort: low-medium (one-time preprocessing + config switch)

Implementation:
1. Add preprocessing script: `data_processing/pre_coarsen_glorys_to_zarr.py`
2. Read GLORYS NetCDF daily files
3. Apply coarsening once offline
4. Save coarsened outputs in Zarr
5. Point training config to coarsened store
6. Skip runtime coarsening in dataset path

Pros:
- Largest and most reliable speedup
- Simplifies training-time data path

Cons:
- Requires extra storage and one-time preprocessing job

### Option 2: Batch-level coarsening in collate
Expected speedup: about 2-3x  
Effort: medium

Implementation:
1. Return uncoarsened arrays from dataset
2. Stack in `collate_xarray_aurora`
3. Perform coarsening vectorized at batch level

Pros:
- No extra dataset copy on disk

Cons:
- Larger memory pressure during collate
- More invasive pipeline change

### Option 3: Dask-based lazy coarsening
Expected speedup: uncertain (0.5-2x)  
Effort: medium

Implementation:
1. Build lazy graph in dataset
2. Materialize near collate/transfer step

Pros:
- Potential scheduling improvements

Cons:
- Additional complexity
- May not improve core CPU-bound reduction cost enough

## 6. Execution Plan

### Phase A: Stabilize Measurement Baseline
- [ ] Keep profiler scripts in repo for regression checks
- [ ] Define baseline metrics:
  - sample fetch time
  - batch fetch time
  - throughput (samples/sec)
  - GPU idle ratio (if available)

### Phase B: Implement Option 1 (Pre-coarsen)
- [ ] Write preprocessing script
- [ ] Support CLI args:
  - input root
  - output root
  - coarsen factor
  - variable lists
  - chunking/compression
- [ ] Run on representative subset first
- [ ] Validate shape/coords/NaN-mask semantics
- [ ] Run full conversion job

### Phase C: Integrate Into Training
- [ ] Add config fields for coarsened data path
- [ ] Update loader selection logic
- [ ] Bypass runtime `_coarsen_2d/_coarsen_3d` for pre-coarsened inputs
- [ ] Keep backward-compatible path for raw NetCDF mode

### Phase D: Validate
- [ ] Smoke test DataLoader iteration
- [ ] Compare 2-3 batches old vs new:
  - variable keys
  - tensor shapes
  - normalization behavior
  - metadata consistency
- [ ] Run short training (1 epoch)
- [ ] Compare throughput and loss sanity

### Phase E: Performance Acceptance
Success criteria:
- [ ] Batch load time reduced by >= 5x (target about 10x)
- [ ] No schema regressions in input/target tensors
- [ ] No NaN/mask behavior regressions
- [ ] Training loop remains stable end-to-end

## 7. Risks and Mitigations
- Risk: coordinate/mask mismatch after coarsening  
  Mitigation: explicit validation checks for lat/lon ordering and mask alignment
- Risk: stats mismatch for normalized variables  
  Mitigation: regenerate summary stats on coarsened data if needed
- Risk: storage overhead  
  Mitigation: use compressed Zarr + chunk tuning
- Risk: behavior drift vs current model inputs  
  Mitigation: run side-by-side sample diffs and short training parity run

## 8. Immediate Next Actions
1. Implement `pre_coarsen_glorys_to_zarr.py` with CLI.
2. Convert a 1-3 month subset and benchmark DataLoader.
3. If benchmark confirms expected gains, convert full dataset and switch training config.