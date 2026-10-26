#!/usr/bin/env python3
"""Fit patient-specific CBG response parameters from every available day.

Examples:
    python fit_cbg_model_parameters.py
    python fit_cbg_model_parameters.py --patient 6
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

try:  # Support both ``python AZTID/...`` and module use.
    from .cbg_parameter_fitting import (
        FIT_SCHEMA_VERSION,
        PARAMETER_STORE_NAME,
        InsufficientMealDataError,
        default_parameters_record,
        fit_glucose_response_parameters,
        optimized_parameters_path,
        save_parameters_record,
    )
    from .patient_data import load_patient_data
except ImportError:  # pragma: no cover - exercised when run as a file.
    from cbg_parameter_fitting import (
        FIT_SCHEMA_VERSION,
        PARAMETER_STORE_NAME,
        InsufficientMealDataError,
        default_parameters_record,
        fit_glucose_response_parameters,
        optimized_parameters_path,
        save_parameters_record,
    )
    from patient_data import load_patient_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit CBG response parameters against all available post-meal CGM readings."
    )
    parser.add_argument(
        "--patient", type=int, action="append", metavar="1-25",
        help="Patient to fit; repeat for several patients. Defaults to all 25 patients.",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path(__file__).resolve().parent,
        help="AZTID data directory (defaults to this script's directory).",
    )
    parser.add_argument(
        "--parameters-dir", type=Path, default=None,
        help="Directory for per-subject JSON files (default: <data-dir>/Optimized CBG Model Parameters).",
    )
    parser.add_argument(
        "--post-meal-window-minutes", type=float, default=240.0, metavar="MINUTES",
        help="Fixed post-meal fitting/plotting horizon; default: 240 minutes.",
    )
    parser.add_argument(
        "--max-nfev", type=int, default=250, metavar="COUNT",
        help="Maximum nonlinear least-squares evaluations per patient; default: 250.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    patients = args.patient or list(range(1, 26))
    if any(not 1 <= patient <= 25 for patient in patients):
        raise SystemExit("--patient must be an integer from 1 to 25.")
    if args.post_meal_window_minutes <= 0:
        raise SystemExit("--post-meal-window-minutes must be positive.")
    if args.max_nfev <= 0:
        raise SystemExit("--max-nfev must be positive.")

    data_dir = args.data_dir.resolve()
    parameters_dir = (args.parameters_dir or data_dir / PARAMETER_STORE_NAME).resolve()
    records: list[dict[str, object]] = []
    for patient in dict.fromkeys(patients):  # preserve order while ignoring repeated flags
        data = load_patient_data(data_dir, patient)
        try:
            parameters, metadata = fit_glucose_response_parameters(
                data,
                post_meal_window_minutes=args.post_meal_window_minutes,
                max_nfev=args.max_nfev,
            )
            record: dict[str, object] = {
                "schema_version": FIT_SCHEMA_VERSION,
                "patient": patient,
                "n_days": int(data["date"].nunique()),
                "parameters": asdict(parameters),
                **metadata,
            }
            after = metadata["metrics_after"]
            print(
                f"Subject {patient}: {metadata['fit_status']}; "
                f"{metadata['n_meals']} meals, {after['n']} points, RMSE {after['rmse']:.2f} mg/dL"
            )
        except InsufficientMealDataError as error:
            record = default_parameters_record(patient, reason=str(error))
            record["n_days"] = int(data["date"].nunique())
            print(f"Subject {patient}: not fitted ({error})")
        path = save_parameters_record(record, optimized_parameters_path(parameters_dir, patient))
        records.append({
            "patient": patient,
            "fit_status": record["fit_status"],
            "parameters_file": path.name,
            "metrics_after": record.get("metrics_after"),
        })

    summary_path = parameters_dir / "fit_summary.json"
    summary_path.write_text(
        json.dumps({"schema_version": FIT_SCHEMA_VERSION, "subjects": records}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved fitted response parameters to: {parameters_dir}")


if __name__ == "__main__":
    main()
