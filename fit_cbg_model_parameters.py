#!/usr/bin/env python3
"""Fit patient-specific CBG response parameters from every available day.

The two response shapes -- where the carbohydrate appearance rate and the
insulin action rate peak -- are hyperparameters, set from the literature and
held fixed.  ``--carb-peak`` and ``--insulin-peak`` change them;
``--fit-shapes`` searches for them instead, which is how the previous version
of this script behaved and is not recommended.  See the comment on
``CARB_PEAK_PRESETS`` in cbg_model_analysis.py.

Examples:
    python3 fit_cbg_model_parameters.py
    python3 fit_cbg_model_parameters.py --patient 6
    python3 fit_cbg_model_parameters.py --patient 6 --icr-prior-strength 0
    python3 fit_cbg_model_parameters.py --carb-peak slow --insulin-peak 120
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

try:  # Support both ``python AZTID/...`` and module use.
    from .cbg_model_analysis import (
        CARB_PEAK_PRESETS,
        INSULIN_PEAK_PRESETS,
        GlucoseResponseParameters,
        WindowSelection,
        resolve_peak_minutes,
    )
    from .cbg_parameter_fitting import (
        FIT_SCHEMA_VERSION,
        PARAMETER_STORE_NAME,
        InsufficientMealDataError,
        default_parameters_record,
        fit_glucose_response_parameters,
        optimized_parameters_path,
        save_parameters_record,
        _json_safe,
    )
    from .patient_data import load_patient_data
except ImportError:  # pragma: no cover - exercised when run as a file.
    from cbg_model_analysis import (
        CARB_PEAK_PRESETS,
        INSULIN_PEAK_PRESETS,
        GlucoseResponseParameters,
        WindowSelection,
        resolve_peak_minutes,
    )
    from cbg_parameter_fitting import (
        FIT_SCHEMA_VERSION,
        PARAMETER_STORE_NAME,
        InsufficientMealDataError,
        default_parameters_record,
        fit_glucose_response_parameters,
        optimized_parameters_path,
        save_parameters_record,
        _json_safe,
    )
    from patient_data import load_patient_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit CBG response parameters against all anchored CGM trajectories. "
            "Carbohydrate and insulin sensitivity are separated using correction "
            "windows and a carbohydrate-ratio prior; see cbg_parameter_fitting.py."
        )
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
        help="Anchored trajectory length; default: 240 minutes.",
    )
    parser.add_argument(
        "--min-carb-grams", type=float, default=10.0, metavar="GRAMS",
        help="Smallest carbohydrate entry that anchors a meal window; default: 10 g.",
    )
    parser.add_argument(
        "--no-correction-windows", action="store_true",
        help=(
            "Skip windows anchored at a bolus with no food. Those windows are the "
            "main evidence separating insulin sensitivity from carbohydrate "
            "sensitivity, so expect the two to become harder to tell apart."
        ),
    )
    defaults = GlucoseResponseParameters()
    parser.add_argument(
        "--carb-peak", default=None, metavar="PRESET|MINUTES",
        help=(
            "Where the carbohydrate appearance rate peaks: one of "
            + "/".join(f"{k} ({v:.0f} min)" for k, v in CARB_PEAK_PRESETS.items())
            + f", or a number of minutes. Default: {defaults.food_peak_minutes:.0f}. "
            "This is a hyperparameter, not a fitted value."
        ),
    )
    parser.add_argument(
        "--insulin-peak", default=None, metavar="PRESET|MINUTES",
        help=(
            "Where the insulin action rate peaks, measured from delivery: one of "
            + "/".join(f"{k} ({v:.0f} min)" for k, v in INSULIN_PEAK_PRESETS.items())
            + f", or a number of minutes. Default: {defaults.insulin_peak_minutes:.0f}. "
            "This is a hyperparameter, not a fitted value."
        ),
    )
    parser.add_argument(
        "--fit-shapes", action="store_true",
        help=(
            "Search for the two peak times instead of taking them from the "
            "literature. Not recommended: both are properties of a meal or a "
            "delivery occasion rather than of a subject, and the search pinned "
            "a quarter of the cohort against its bounds."
        ),
    )
    parser.add_argument(
        "--icr-prior-strength", type=float, default=8.0, metavar="WEIGHT",
        help=(
            "Strength of the prior tying carb/insulin sensitivity ratio to the "
            "subject's own carbohydrate ratio (rules of 500 and 1800). "
            "0 disables it; default: 8."
        ),
    )
    parser.add_argument(
        "--use-reversion", action="store_true",
        help=(
            "Add a glucose-returns-to-usual-level term. Improves prediction by "
            "roughly 10 points of skill but absorbs the insulin effect, so the "
            "fitted sensitivities stop being interpretable. Off by default."
        ),
    )
    parser.add_argument(
        "--holdout-every", type=int, default=4, metavar="N",
        help="Hold out every Nth day for out-of-sample metrics; default: 4.",
    )
    parser.add_argument(
        "--max-nfev", type=int, default=200, metavar="COUNT",
        help="Maximum nonlinear least-squares evaluations per start; default: 200.",
    )
    parser.add_argument(
        "--no-multistart", action="store_true",
        help="Use a single starting point instead of the multistart grid.",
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
    if args.icr_prior_strength < 0:
        raise SystemExit("--icr-prior-strength must not be negative.")
    if args.holdout_every < 2:
        raise SystemExit("--holdout-every must be at least 2.")
    try:
        carb_peak = (
            None if args.carb_peak is None
            else resolve_peak_minutes(args.carb_peak, CARB_PEAK_PRESETS)
        )
        insulin_peak = (
            None if args.insulin_peak is None
            else resolve_peak_minutes(args.insulin_peak, INSULIN_PEAK_PRESETS)
        )
    except ValueError as error:
        raise SystemExit(str(error)) from None

    data_dir = args.data_dir.resolve()
    parameters_dir = (args.parameters_dir or data_dir / PARAMETER_STORE_NAME).resolve()
    selection = WindowSelection(
        post_meal_window_minutes=args.post_meal_window_minutes,
        min_carb_grams=args.min_carb_grams,
        include_correction_windows=not args.no_correction_windows,
    )

    records: list[dict[str, object]] = []
    for patient in dict.fromkeys(patients):  # preserve order while ignoring repeats
        data = load_patient_data(data_dir, patient)
        try:
            parameters, metadata = fit_glucose_response_parameters(
                data,
                selection=selection,
                icr_prior_strength=args.icr_prior_strength,
                holdout_every=args.holdout_every,
                max_nfev=args.max_nfev,
                multistart=not args.no_multistart,
                use_reversion=args.use_reversion,
                carb_peak=carb_peak,
                insulin_peak=insulin_peak,
                fit_shapes=args.fit_shapes,
            )
            record: dict[str, object] = {
                "schema_version": FIT_SCHEMA_VERSION,
                "patient": patient,
                "parameters": asdict(parameters),
                **metadata,
            }
            after = metadata["metrics_after"]
            holdout = metadata["holdout"]
            identifiability = metadata["identifiability"]
            test_skill = (
                f"{holdout['test']['skill_vs_flat']:+.1%}" if holdout else "n/a"
            )
            print(
                f"Subject {patient}: {metadata['n_meal_windows']} meal + "
                f"{metadata['n_correction_windows']} correction windows; "
                f"CSF {parameters.carb_sensitivity:.2f} mg/dL/g, "
                f"ISF {parameters.insulin_sensitivity:.1f} mg/dL/U; "
                f"RMSE {after['rmse']:.1f} vs flat {after['rmse_flat']:.1f} "
                f"(skill {after['skill_vs_flat']:+.1%}, held-out {test_skill})"
            )
            for caveat in metadata.get("caveats", ()):
                print(f"    CAVEAT {caveat}")
            shape_bounds = [
                name
                for name in identifiability["parameters_at_bounds"]
                if name.endswith("_minutes")
            ]
            if shape_bounds:
                print("    shape at bounds: " + ", ".join(shape_bounds))
            if after["skill_vs_flat"] <= 0:
                print("    WARNING: no better than assuming glucose stays flat.")
        except InsufficientMealDataError as error:
            record = default_parameters_record(patient, reason=str(error))
            record["n_days"] = int(data["date"].nunique())
            print(f"Subject {patient}: not fitted ({error})")
        path = save_parameters_record(record, optimized_parameters_path(parameters_dir, patient))
        records.append({
            "patient": patient,
            "fit_status": record["fit_status"],
            "parameters_file": path.name,
            "carb_sensitivity": record["parameters"]["carb_sensitivity"],
            "insulin_sensitivity": record["parameters"]["insulin_sensitivity"],
                "metrics_after": record.get("metrics_after"),
            "holdout_test": (record.get("holdout") or {}).get("test"),
            "response_shapes": record.get("response_shapes"),
            "identifiability": record.get("identifiability"),
        })

    # The summary describes the cohort under ONE set of settings.  Rewriting
    # it from a subset would either drop the subjects that were not refitted
    # or mix results from different settings under one "settings" block, and
    # both are worse than leaving the previous summary alone -- so a partial
    # run refreshes the per-subject files it was asked for and says plainly
    # that the cohort summary is now behind.
    summary_path = parameters_dir / "fit_summary.json"
    fitted = {int(entry["patient"]) for entry in records}
    all_patients = set(range(1, 26))
    if fitted >= all_patients:
        summary_path.write_text(
            json.dumps(
                _json_safe({
                    "schema_version": FIT_SCHEMA_VERSION,
                    "settings": {
                        "window_selection": asdict(selection),
                        "icr_prior_strength": args.icr_prior_strength,
                        "use_reversion": args.use_reversion,
                        "holdout_every": args.holdout_every,
                        # The shapes are a setting of the run, not a result of
                        # it, so they belong here beside the window selection.
                        "response_shapes": {
                            "source": "fitted" if args.fit_shapes else "literature",
                            "food_peak_minutes": (
                                carb_peak
                                if carb_peak is not None
                                else GlucoseResponseParameters().food_peak_minutes
                            ),
                            "insulin_peak_minutes": (
                                insulin_peak
                                if insulin_peak is not None
                                else GlucoseResponseParameters().insulin_peak_minutes
                            ),
                        },
                    },
                    "subjects": records,
                }),
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
    elif summary_path.exists():
        print(
            f"Left {summary_path.name} unchanged: it describes all 25 subjects "
            "under one set of settings, and this run covered "
            f"{len(fitted)}. Re-run without --patient to refresh it."
        )
    print(f"Saved fitted response parameters to: {parameters_dir}")


if __name__ == "__main__":
    main()
