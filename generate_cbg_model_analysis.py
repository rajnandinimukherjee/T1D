#!/usr/bin/env python3
"""Create a daily true-CGM versus CBG-model comparison plot.

The CBG model includes carbohydrate absorption, basal insulin, meal boluses,
non-meal/correction boluses, and continuing insulin-on-board effects.

Example:
    python3 generate_cbg_model_analysis.py --patient 6 --date 09-12-2023
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

try:  # Support both ``python AZTID/...`` and module use.
    from .cbg_model_analysis import GlucoseResponseParameters, add_iob_column
    from .cbg_parameter_fitting import PARAMETER_STORE_NAME, load_optimized_parameters
    from .patient_data import load_patient_data
    from .visualization_plots import draw_daily_plot
except ImportError:  # pragma: no cover - exercised when run as a file.
    from cbg_model_analysis import GlucoseResponseParameters, add_iob_column
    from cbg_parameter_fitting import PARAMETER_STORE_NAME, load_optimized_parameters
    from patient_data import load_patient_data
    from visualization_plots import draw_daily_plot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot one day of CGM with CBG-model predictions.")
    parser.add_argument("--patient", type=int, required=True, metavar="1-25")
    parser.add_argument("--date", required=True, metavar="DD-MM-YYYY", help="Date to analyse.")
    parser.add_argument(
        "--data-dir", type=Path, default=Path(__file__).resolve().parent,
        help="AZTID data directory (defaults to this script's directory).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Output root (default: <data-dir>/Generated CBG Model Analysis).",
    )
    parser.add_argument(
        "--parameters-dir", type=Path, default=None,
        help="Directory holding fitted Subject <n>.json files (default: <data-dir>/Optimized CBG Model Parameters).",
    )
    parser.add_argument(
        "--use-default-parameters", action="store_true",
        help="Use the built-in illustrative parameters instead of the subject-specific fitted values.",
    )
    parser.add_argument(
        "--insulin-window-minutes", type=float, default=None, metavar="MINUTES",
        help="Override fitted insulin-action and IOB duration for this plot only.",
    )
    return parser.parse_args()


def parse_date(value: str) -> pd.Timestamp:
    try:
        return pd.to_datetime(value, format="%d-%m-%Y", errors="raise").normalize()
    except (TypeError, ValueError) as error:
        raise SystemExit(f"Invalid --date {value!r}; use DD-MM-YYYY (for example, 09-12-2023).") from error


def main() -> None:
    args = parse_args()
    if not 1 <= args.patient <= 25:
        raise SystemExit("--patient must be an integer from 1 to 25.")
    data_dir = args.data_dir.resolve()
    parameters_dir = (args.parameters_dir or data_dir / PARAMETER_STORE_NAME).resolve()
    if args.use_default_parameters:
        parameters = GlucoseResponseParameters()
    else:
        try:
            parameters = load_optimized_parameters(parameters_dir, args.patient)
        except (FileNotFoundError, ValueError) as error:
            raise SystemExit(str(error)) from error
    if args.insulin_window_minutes is not None:
        if args.insulin_window_minutes <= parameters.insulin_peak_minutes:
            raise SystemExit(
                "--insulin-window-minutes must exceed the active insulin peak "
                f"({parameters.insulin_peak_minutes:g} minutes)."
            )
        parameters = replace(
            parameters,
            insulin_duration_minutes=args.insulin_window_minutes,
            iob_duration_minutes=args.insulin_window_minutes,
        )
    data = add_iob_column(load_patient_data(data_dir, args.patient), parameters)
    selected_date = parse_date(args.date)
    day = data[data["date"].eq(selected_date)]
    if day.empty:
        first_day = data["date"].min().strftime("%d-%m-%Y")
        last_day = data["date"].max().strftime("%d-%m-%Y")
        raise SystemExit(f"No readings on {args.date}; available dates are {first_day} through {last_day}.")

    output_root = args.output_dir or data_dir / "Generated CBG Model Analysis"
    output_dir = output_root.resolve() / f"Subject {args.patient}"
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = draw_daily_plot(day, output_dir, parameters, insulin_history=data, include_model=True)
    source = "default" if args.use_default_parameters else f"fitted Subject {args.patient}"
    print(f"Created CBG-model comparison plot with {source} parameters: {plot_path}")


if __name__ == "__main__":
    main()
