#!/usr/bin/env python3
"""
Plot validation loss versus trainable parameter count for the OFM
model-size scalability study.

Example:
    python scalability_curve.py \
        --entity nmaheshwa-bnl \
        --project ofm_model_size_scaling \
        --xxxs-run-id RUN_ID \ id: dmi7zznk
        --xxs-run-id RUN_ID \ id: yx5g9528 (og)
        --xs-run-id RUN_ID \ id: flgfn3la
        --s-run-id RUN_ID \ id: 1b26rka8
        --max-step 2750

Notes:
- The x-axis uses measured trainable parameter counts.
- The last non-null val/loss at or before --max-step is used.
- Omit --max-step to use the final available val/loss in each run.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import wandb


# Measured with the OASIS builder using full stage configurations
# and use_small_model=false.
PARAMETER_COUNTS = {
    "XXXS": 6_909_456,
    "XXS": 12_112_496,
    "XS": 31_007_280,
    "S": 98_877_936,
}

MODEL_ORDER = ["XXXS", "XXS", "XS", "S"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot OFM validation loss versus parameter count."
    )

    parser.add_argument("--entity", required=True)
    parser.add_argument("--project", required=True)

    parser.add_argument("--xxxs-run-id", required=True)
    parser.add_argument("--xxs-run-id", required=True)
    parser.add_argument("--xs-run-id", required=True)
    parser.add_argument("--s-run-id", required=True)

    parser.add_argument(
        "--max-step",
        type=int,
        default=None,
        help=(
            "Use the last validation loss at or before this W&B step. "
            "Recommended for a matched training-budget comparison."
        ),
    )

    parser.add_argument(
        "--png-output",
        type=Path,
        default=Path("validation_loss_vs_parameters.png"),
    )

    parser.add_argument(
        "--pdf-output",
        type=Path,
        default=Path("validation_loss_vs_parameters.pdf"),
    )

    parser.add_argument(
        "--csv-output",
        type=Path,
        default=Path("validation_loss_vs_parameters.csv"),
    )

    return parser.parse_args()


def get_validation_loss(
    api: wandb.Api,
    run_path: str,
    max_step: int | None,
) -> tuple[float, int]:
    """
    Return the last non-null val/loss and its W&B step.

    Uses scan_history rather than run.summary so the selected value can
    be restricted to a matched global-step budget.
    """
    run = api.run(run_path)

    records = []

    for row in run.scan_history(keys=["_step", "val/loss"]):
        step = row.get("_step")
        value = row.get("val/loss")

        if step is None or value is None:
            continue

        step = int(step)

        if max_step is not None and step > max_step:
            continue

        records.append((step, float(value)))

    if not records:
        limit_text = (
            f" at or before step {max_step}"
            if max_step is not None
            else ""
        )
        raise RuntimeError(
            f"No non-null val/loss found for {run_path}{limit_text}."
        )

    records.sort(key=lambda item: item[0])
    selected_step, selected_loss = records[-1]

    return selected_loss, selected_step


def build_results(
    api: wandb.Api,
    entity: str,
    project: str,
    run_ids: dict[str, str],
    max_step: int | None,
) -> pd.DataFrame:
    rows = []

    for model in MODEL_ORDER:
        run_id = run_ids[model]
        run_path = f"{entity}/{project}/{run_id}"

        print(f"Reading {model}: {run_path}")

        validation_loss, selected_step = get_validation_loss(
            api=api,
            run_path=run_path,
            max_step=max_step,
        )

        parameter_count = PARAMETER_COUNTS[model]

        rows.append(
            {
                "Model": model,
                "Run ID": run_id,
                "Parameters": parameter_count,
                "Parameters (M)": parameter_count / 1e6,
                "Validation Loss": validation_loss,
                "Selected W&B Step": selected_step,
            }
        )

    dataframe = pd.DataFrame(rows)

    dataframe["Model"] = pd.Categorical(
        dataframe["Model"],
        categories=MODEL_ORDER,
        ordered=True,
    )

    return dataframe.sort_values("Model").reset_index(drop=True)


def plot_scaling(
    dataframe: pd.DataFrame,
    png_output: Path,
    pdf_output: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 5.6), dpi=300)

    x = dataframe["Parameters"]
    y = dataframe["Validation Loss"]

    ax.plot(x, y, marker="o", linewidth=2, markersize=9)

    # for _, row in dataframe.iterrows():
    #     label = (
    #         f"{row['Model']}\n"
    #         f"{row['Parameters (M)']:.1f}M"
    #     )

    #     ax.annotate(
    #         label,
    #         xy=(row["Parameters"], row["Validation Loss"]),
    #         # xytext=(7, 7),
    #         # textcoords="offset points",
    #         # fontsize=10,
    #     )

    ax.set_xscale("log")

    ax.set_xlabel(
        "Trainable Parameters",
        fontsize=13,
    )
    ax.set_ylabel(
        "Validation Loss",
        fontsize=13,
    )
    ax.set_title(
        "A-OASIS Model Scalability",
        fontsize=16,
        fontweight="bold",
    )

    ax.grid(axis="both", alpha=0.25)

    # Display parameter ticks using readable model-scale values.
    ax.set_xticks(list(PARAMETER_COUNTS.values()))
    ax.set_xticklabels(
        [
            f"{PARAMETER_COUNTS[model] / 1e6:.1f}M"
            for model in MODEL_ORDER
        ]
    )

    fig.tight_layout()

    png_output.parent.mkdir(parents=True, exist_ok=True)
    pdf_output.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        png_output,
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        pdf_output,
        bbox_inches="tight",
    )

    plt.close(fig)


def main() -> None:
    args = parse_args()

    run_ids = {
        "XXXS": args.xxxs_run_id,
        "XXS": args.xxs_run_id,
        "XS": args.xs_run_id,
        "S": args.s_run_id,
    }

    api = wandb.Api()

    dataframe = build_results(
        api=api,
        entity=args.entity,
        project=args.project,
        run_ids=run_ids,
        max_step=args.max_step,
    )

    args.csv_output.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(args.csv_output, index=False)

    plot_scaling(
        dataframe=dataframe,
        png_output=args.png_output,
        pdf_output=args.pdf_output,
    )

    print("\nSelected scalability results:")
    print(
        dataframe[
            [
                "Model",
                "Parameters (M)",
                "Validation Loss",
                "Selected W&B Step",
                "Run ID",
            ]
        ].to_string(index=False)
    )

    print(f"\nSaved PNG: {args.png_output}")
    print(f"Saved PDF: {args.pdf_output}")
    print(f"Saved CSV: {args.csv_output}")


if __name__ == "__main__":
    main()