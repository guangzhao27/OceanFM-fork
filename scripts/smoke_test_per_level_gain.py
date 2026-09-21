"""CPU smoke test for the decoder's per-(variable, level) output gain.

The gain only earns its place if it is an EXACT identity at initialisation: that is
what lets an existing run be warm-started into the new architecture instead of
retrained. This test pins that property, plus the three ways it could silently be
wrong (gain dropped on load, gain frozen out of the graph, gain misaligned with the
batch's levels).

Run:  python scripts/smoke_test_per_level_gain.py
"""
import sys
from datetime import datetime
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.oasis import Batch, Metadata  # noqa: E402
from src.models.oasis.model import OASIS  # noqa: E402

LEVELS = (0.5, 10.0, 100.0, 1000.0)
SURF = ("zos",)
ATMOS = ("thetao", "so")
H, W, PATCH = 32, 64, 4


def make_model(gain_levels=None, seed: int = 0) -> OASIS:
    torch.manual_seed(seed)
    return OASIS(
        surf_vars=SURF,
        static_vars=("lsm",),
        atmos_vars=ATMOS,
        patch_size=PATCH,
        embed_dim=32,
        num_heads=4,
        latent_levels=4,
        encoder_depths=(1, 1, 1),
        encoder_num_heads=(1, 2, 4),
        decoder_depths=(1, 1, 1),
        decoder_num_heads=(4, 2, 1),
        max_history_size=2,
        gain_levels=gain_levels,
    )


def make_batch(levels=LEVELS, seed: int = 1) -> Batch:
    torch.manual_seed(seed)
    b, t, c = 1, 2, len(levels)
    return Batch(
        surf_vars={v: torch.randn(b, t, H, W) for v in SURF},
        static_vars={"lsm": torch.randn(H, W)},
        atmos_vars={v: torch.randn(b, t, c, H, W) for v in ATMOS},
        metadata=Metadata(
            lat=torch.linspace(89.0, -89.0, H),
            lon=torch.linspace(0.0, 359.0, W),
            time=(datetime(2020, 1, 1),) * b,
            atmos_levels=tuple(levels),
        ),
    )


def identity_normalisation() -> None:
    """The dataset owns normalisation in this repo; do the same here."""
    Batch.normalise = lambda self, surf_stats=None: self
    Batch.unnormalise = lambda self, surf_stats=None: self


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))
    if not ok:
        raise SystemExit(1)


def main() -> None:
    identity_normalisation()
    torch.set_grad_enabled(True)

    plain = make_model(gain_levels=None, seed=0).eval()
    gained = make_model(gain_levels=LEVELS, seed=0).eval()

    # ---------------------------------------------------------------- 1. warm start
    # A checkpoint from a run WITHOUT the gain must load non-strictly, contribute
    # nothing unexpected, and leave the gain at its initialisation.
    missing, unexpected = gained.load_state_dict(plain.state_dict(), strict=False)
    check(
        "warm start: only the gain is missing, nothing is unexpected",
        all("atmos_gain" in k for k in missing) and not unexpected,
        f"{len(missing)} missing, {len(unexpected)} unexpected",
    )
    gains = torch.cat([g.detach().flatten() for g in gained.decoder.atmos_gain.values()])
    check("warm start: gain initialised to exactly 1", bool((gains == 1.0).all()),
          f"{gains.numel()} params, min {gains.min():.6f} max {gains.max():.6f}")

    # ------------------------------------------------- 2. identity at initialisation
    batch = make_batch()
    with torch.no_grad():
        out_plain = plain(batch)
        out_gained = gained(batch)
    worst = max(
        (out_plain.atmos_vars[v] - out_gained.atmos_vars[v]).abs().max().item()
        for v in ATMOS
    )
    check("gain=1 reproduces the model without the gain, bit for bit", worst == 0.0,
          f"max |diff| = {worst:.3e}")

    # ------------------------------------------------------- 3. the gain is per level
    # Doubling one level's gain must double exactly that level's output and touch
    # nothing else (the head input does not depend on the gain).
    with torch.no_grad():
        gained.decoder.atmos_gain["thetao"][1] = 2.0
        out_scaled = gained(batch)
    ref, new = out_plain.atmos_vars["thetao"], out_scaled.atmos_vars["thetao"]
    lvl_err = (new[:, :, 1] - 2.0 * ref[:, :, 1]).abs().max().item()
    other_err = max(
        (new[:, :, i] - ref[:, :, i]).abs().max().item()
        for i in range(len(LEVELS)) if i != 1
    )
    check("a level's gain scales exactly that level", lvl_err == 0.0, f"err {lvl_err:.3e}")
    check("and leaves the other levels untouched", other_err == 0.0, f"err {other_err:.3e}")
    check("and leaves the other variables untouched",
          (out_scaled.atmos_vars["so"] - ref.new_tensor(0) - out_plain.atmos_vars["so"])
          .abs().max().item() == 0.0)

    # --------------------------------------------- 4. indexed by depth VALUE, not slot
    # Evaluating on a subset of the trained levels must pick up each level's own gain.
    with torch.no_grad():
        for i, g in enumerate([3.0, 5.0, 7.0, 11.0]):
            gained.decoder.atmos_gain["thetao"][i] = g
        subset = (LEVELS[0], LEVELS[2])
        sub_batch = make_batch(levels=subset)
        sub_plain = plain(sub_batch)
        sub_gained = gained(sub_batch)
    err0 = (sub_gained.atmos_vars["thetao"][:, :, 0]
            - 3.0 * sub_plain.atmos_vars["thetao"][:, :, 0]).abs().max().item()
    err1 = (sub_gained.atmos_vars["thetao"][:, :, 1]
            - 7.0 * sub_plain.atmos_vars["thetao"][:, :, 1]).abs().max().item()
    check("a level subset picks up each level's own gain (indexed by depth value)",
          err0 == 0.0 and err1 == 0.0, f"errs {err0:.3e} / {err1:.3e}")

    try:
        gained(make_batch(levels=(0.5, 42.0)))
    except ValueError as e:
        check("an unknown level is rejected loudly", "gain was built for levels" in str(e))
    else:
        check("an unknown level is rejected loudly", False, "no error raised")

    # -------------------------------------------------------- 5. the gain is trainable
    trainable = make_model(gain_levels=LEVELS, seed=0).train()
    pred = trainable(make_batch())
    sum(v.pow(2).mean() for v in pred.atmos_vars.values()).backward()
    grad = trainable.decoder.atmos_gain["thetao"].grad
    check("gradient reaches the gain",
          grad is not None and torch.isfinite(grad).all() and grad.abs().max() > 0,
          f"|grad| max {grad.abs().max().item():.3e}" if grad is not None else "no grad")

    n_gain = sum(g.numel() for g in trainable.decoder.atmos_gain.values())
    n_total = sum(p.numel() for p in trainable.parameters())
    print(f"\ncost: {n_gain} gain parameters out of {n_total} "
          f"({100 * n_gain / n_total:.4f}% of this test model)")
    print("all checks passed")


if __name__ == "__main__":
    main()
