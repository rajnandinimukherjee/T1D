#!/usr/bin/env python3
"""Generate CGM daily and statistical-summary visualisations for an AZT1D subject.

Example:
    python3 generate_visual_statistics.py --patient 6
    python3 generate_visual_statistics.py --patient 6 --plot-one-day 17-12-2023

The script expects the AZTID folder layout distributed with the dataset.  It
writes into ``Generated Visual Statistics`` by default, so the supplied
reference images in ``Visual Statistics`` are never replaced.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

try:  # Support both ``python AZTID/generate_visual_statistics.py`` and module use.
    from .patient_data import load_patient_data
    from .visualization_plots import daily_statistics, draw_daily_plot, save_summary_plots
except ImportError:  # pragma: no cover - exercised when run as a file.
    from patient_data import load_patient_data
    from visualization_plots import daily_statistics, draw_daily_plot, save_summary_plots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create the AZT1D daily CGM and statistical-summary plots."
    )
    parser.add_argument(
        "--patient",
        type=int,
        required=True,
        metavar="1-25",
        help="Anonymised subject number (1 through 25).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="AZTID data directory (defaults to this script's directory).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory in which to create 'Subject N'. Defaults to "
            "<data-dir>/Generated Visual Statistics."
        ),
    )
    day_selection = parser.add_mutually_exclusive_group()
    day_selection.add_argument(
        "--plot-all-days",
        action="store_true",
        help="Create a reading plot for every recorded day (the default).",
    )
    day_selection.add_argument(
        "--plot-one-day",
        metavar="DD-MM-YYYY",
        help="Create a daily reading plot only for this date (for example, 17-12-2023).",
    )
    return parser.parse_args()


def requested_day(value: str) -> pd.Timestamp:
    """Parse the documented day-only CLI format without accepting ambiguity."""
    try:
        return pd.to_datetime(value, format="%d-%m-%Y", errors="raise").normalize()
    except (TypeError, ValueError) as error:
        raise SystemExit(
            f"Invalid --plot-one-day value {value!r}; use DD-MM-YYYY (for example, 17-12-2023)."
        ) from error


def open_image(image_path: Path) -> None:
    """Open an image in the OS default viewer without delaying plot generation."""
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(image_path)])
        elif os.name == "nt":
            os.startfile(image_path)  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", str(image_path)])
    except OSError as error:
        print(f"Could not open {image_path}: {error}", file=sys.stderr)


def main() -> None:
    args = parse_args()
    if not 1 <= args.patient <= 25:
        raise SystemExit("--patient must be an integer from 1 to 25.")

    data_dir = args.data_dir.resolve()
    output_root = args.output_dir if args.output_dir else data_dir / "Generated Visual Statistics"
    output_dir = output_root.resolve() / f"Subject {args.patient}"
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_patient_data(data_dir, args.patient)
    if args.plot_one_day is None:
        stats = daily_statistics(data)
        summary_path = save_summary_plots(stats, output_dir)
        for _, day in data.groupby("date", sort=True):
            draw_daily_plot(day, output_dir, include_model=False)
        open_image(summary_path)
        print(f"Created {len(stats) + 1} plots in {output_dir}")
        return

    selected_date = requested_day(args.plot_one_day)
    day = data[data["date"].eq(selected_date)]
    if day.empty:
        first_day = data["date"].min().strftime("%d-%m-%Y")
        last_day = data["date"].max().strftime("%d-%m-%Y")
        raise SystemExit(
            f"No CGM readings for {selected_date.strftime('%d-%m-%Y')} in Subject {args.patient}. "
            f"Available dates run from {first_day} through {last_day}."
        )
    summary_path = save_summary_plots(daily_statistics(data), output_dir)
    daily_path = draw_daily_plot(day, output_dir, include_model=False)
    open_image(summary_path)
    open_image(daily_path)
    print(f"Created 2 plots in {output_dir}")


if __name__ == "__main__":
    main()
