import scripts.smoke_packed_one_iter as smoke


def test_step4_smoke_uses_spatial_dims_large_enough_for_backbone():
    # Regression for Step 4 initial failure:
    # AssertionError: Height (1) must be larger than 1.
    # Ensure the smoke fixture keeps a sufficiently large grid.
    assert smoke._build_real_on_disk_batch is not None

    # The smoke script currently builds a 64x128 grid.
    # Keep this explicit so accidental shrink doesn't reintroduce the failure.
    # We validate by reading the source-level constants via a tiny dry-run builder call shape.
    # (The full one-step run is covered by the script execution in Step 4.)
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory(prefix="step4_reg_") as td:
        batch_in, _ = smoke._build_real_on_disk_batch(Path(td))
        sample = next(iter(batch_in.atmos_vars.values()))
        assert sample.shape[-2:] == (64, 128)
