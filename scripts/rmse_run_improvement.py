#!/usr/bin/env python3
"""
Plot variable-level relative RMSE improvement from XXXS to S using W&B.

Improvement (%) =
    100 * (RMSE_XXXS - RMSE_S) / RMSE_XXXS

Usage:
    python plot_rmse_improvement.py \
        --entity nmaheshwa-bnl \
        --project ofm_model_size_scaling \
        --xxxs-run-id dmi7zznk \
        --s-run-id 1b26rka8

Requirements:
    pip install wandb pandas matplotlib
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt
import pandas as pd
import wandb


METRICS: Final[dict[str, tuple[str, str]]] = {
    # Atmosphere
    "val/atmos_rel_rmse_ta": ("Atmosphere", "Air temperature"),
    "val/atmos_rel_rmse_ua": ("Atmosphere", "Zonal wind"),
    "val/atmos_rel_rmse_va": ("Atmosphere", "Meridional wind"),
    "val/atmos_rel_rmse_hus": ("Atmosphere", "Specific humidity"),
    "val/atmos_rel_rmse_zg": ("Atmosphere", "Geopotential height"),
    "val/surf_rel_rmse_tas": (
        "Atmosphere",
        "Near-surface air temperature",
    ),
    "val/surf_rel_rmse_pr": ("Atmosphere", "Precipitation"),

    # Ocean
    "val/atmos_rel_rmse_thetao": ("Ocean", "Ocean temperature"),
    "val/atmos_rel_rmse_so": ("Ocean", "Salinity"),
    "val/atmos_rel_rmse_uo": ("Ocean", "Zonal ocean current"),
    "val/atmos_rel_rmse_vo": ("Ocean", "Meridional ocean current"),
    "val/surf_rel_rmse_tos": ("Ocean", "Sea-surface temperature"),
    "val/surf_rel_rmse_zos": ("Ocean", "Sea-surface height"),

    # Land
    "val/atmos_rel_rmse_tsl": ("Land", "Soil temperature"),
    "val/surf_rel_rmse_mrsos": ("Land", "Soil moisture"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot variable-level RMSE improvement from XXXS to S."
    )
    parser.add_argument("--entity", required=True, help="W&B entity or team")
    parser.add_argument("--project", required=True, help="W&B project name")
    parser.add_argument("--xxxs-run-id", required=True, help="XXXS W&B run ID")
    parser.add_argument("--s-run-id", required=True, help="S W&B run ID")
    parser.add_argument(
        "--max-step",
        type=int,
        default=None,
        help=(
            "Optional matched W&B step. Only values at or before this step "
            "are used."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("rmse_improvement_xxxs_to_s.png"),
        help="Output PNG path",
    )
    parser.add_argument(
        "--csv-output",
        type=Path,
        default=Path("rmse_improvement_xxxs_to_s.csv"),
        help="Output CSV path",
    )
    return parser.parse_args()


def get_final_metric_values(
    api: wandb.Api,
    run_path: str,
    metric_keys: list[str],
    max_step: int | None,
) -> dict[str, float]:
    """Return the last non-null value for each metric."""
    run = api.run(run_path)

    history_keys = ["_step", *metric_keys]
    history = run.history(
        keys=history_keys,
        pandas=True,
        samples=10000,
    )

    if history.empty:
        raise RuntimeError(f"No W&B history found for {run_path}")

    if max_step is not None:
        history = history.loc[history["_step"] <= max_step]

    if history.empty:
        raise RuntimeError(
            f"No W&B history remained for {run_path} at step <= {max_step}"
        )

    results: dict[str, float] = {}

    for metric in metric_keys:
        if metric not in history.columns:
            raise KeyError(
                f"Metric {metric!r} was not found in run {run_path}"
            )

        valid = history.loc[history[metric].notna(), ["_step", metric]]

        if valid.empty:
            raise ValueError(
                f"Metric {metric!r} has no non-null values in {run_path}"
            )

        results[metric] = float(valid.iloc[-1][metric])

    return results


def build_dataframe(
    xxxs_values: dict[str, float],
    s_values: dict[str, float],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for metric, (domain, variable) in METRICS.items():
        xxxs_rmse = xxxs_values[metric]
        s_rmse = s_values[metric]

        if xxxs_rmse == 0:
            raise ZeroDivisionError(
                f"XXXS RMSE for {metric!r} is zero; "
                "percentage improvement is undefined."
            )

        improvement = 100.0 * (xxxs_rmse - s_rmse) / xxxs_rmse

        rows.append(
            {
                "domain": domain,
                "variable": variable,
                "metric": metric,
                "xxxs_rmse": xxxs_rmse,
                "s_rmse": s_rmse,
                "improvement_percent": improvement,
            }
        )

    df = pd.DataFrame(rows)

    domain_order = {
        "Atmosphere": 0,
        "Ocean": 1,
        "Land": 2,
    }

    df["domain_order"] = df["domain"].map(domain_order)
    df = df.sort_values(
        ["domain_order", "improvement_percent"],
        ascending=[True, True],
    ).reset_index(drop=True)

    return df


def plot_improvement(df: pd.DataFrame, output: Path) -> None:
    """Create three aligned horizontal bar plots, one per domain."""
    domains = ["Atmosphere", "Ocean", "Land"]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 6),
        sharex=True,
        gridspec_kw={"width_ratios": [1.25, 1.1, 0.75]},
    )

    all_values = df["improvement_percent"]
    max_abs = max(abs(all_values.min()), abs(all_values.max()))
    x_limit = max(5.0, max_abs * 1.2)

    for ax, domain in zip(axes, domains):
        domain_df = df.loc[df["domain"] == domain].copy()

        ax.barh(
            domain_df["variable"],
            domain_df["improvement_percent"],
        )

        ax.axvline(0, linewidth=1)
        ax.set_title(domain, fontsize=15, fontweight="bold")
        ax.set_xlim(-x_limit, x_limit)
        ax.grid(axis="x", alpha=0.25)

        for index, value in enumerate(
            domain_df["improvement_percent"]
        ):
            horizontal_alignment = "left" if value >= 0 else "right"
            offset = x_limit * 0.025 if value >= 0 else -x_limit * 0.025

            ax.text(
                value + offset,
                index,
                f"{value:.1f}%",
                va="center",
                ha=horizontal_alignment,
                fontsize=9,
            )

    fig.suptitle(
        "Variable-Level Relative RMSE Improvement from XXXS to S",
        fontsize=17,
        fontweight="bold",
    )

    fig.supxlabel(
        "Relative RMSE improvement (%) — positive values favor S",
        fontsize=13,
    )

    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()

    api = wandb.Api()

    xxxs_path = (
        f"{args.entity}/{args.project}/{args.xxxs_run_id}"
    )
    s_path = f"{args.entity}/{args.project}/{args.s_run_id}"

    metric_keys = list(METRICS)

    print(f"Reading XXXS run: {xxxs_path}")
    xxxs_values = get_final_metric_values(
        api,
        xxxs_path,
        metric_keys,
        args.max_step,
    )

    print(f"Reading S run: {s_path}")
    s_values = get_final_metric_values(
        api,
        s_path,
        metric_keys,
        args.max_step,
    )

    df = build_dataframe(xxxs_values, s_values)

    args.csv_output.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["domain_order"]).to_csv(
        args.csv_output,
        index=False,
    )

    plot_improvement(df, args.output)

    print("\nResults:")
    print(
        df[
            [
                "domain",
                "variable",
                "xxxs_rmse",
                "s_rmse",
                "improvement_percent",
            ]
        ].to_string(index=False)
    )

    print(f"\nSaved chart: {args.output}")
    print(f"Saved values: {args.csv_output}")


if __name__ == "__main__":
    main()