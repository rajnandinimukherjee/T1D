"""Derive hour-of-day pump settings for one subject or the whole cohort.

Reads the fitted CBG response parameters written by
``fit_cbg_model_parameters.py`` and turns them into the three profiles an
insulin pump is tuned with -- basal rate, correction factor and
insulin-to-carbohydrate ratio, one value per hour of the day::

    python derive_pump_settings.py                  # every subject
    python derive_pump_settings.py --patient 6      # one subject
    python derive_pump_settings.py --icr-prior-strength 0  # ICR as evidence

Output goes to ``Derived Pump Settings/Subject N.json``, one file per
subject, plus a ``settings_summary.json`` over the cohort.  Subjects whose
settings cannot be derived get a refusal record rather than no file, so a
refusal is visible in the output rather than being an absence to notice.

See :mod:`cbg_pump_settings` for the method and for what these numbers are
and are not.  They must not be entered into a pump.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:  # Support both ``python AZTID/...`` and module use.
    from .cbg_parameter_fitting import (
        InsufficientMealDataError,
        PARAMETER_STORE_NAME,
        load_fit_record,
        optimized_parameters_path,
        prepare_fit_data,
    )
    from .cbg_pump_settings import (
        CircadianBasis,
        DEFAULT_FASTING_LOOKBACK_MINUTES,
        DEFAULT_HARMONICS,
        DEFAULT_MIN_FASTING_SAMPLES,
        DEFAULT_TARGET_GLUCOSE_MG_DL,
        PUMP_SETTINGS_STORE_NAME,
        PumpSettingsError,
        derive_pump_settings,
        refusal_record,
    )
    from .patient_data import load_patient_data, subject_csv_path
except ImportError:  # pragma: no cover - exercised when run as a file.
    from cbg_parameter_fitting import (
        InsufficientMealDataError,
        PARAMETER_STORE_NAME,
        load_fit_record,
        optimized_parameters_path,
        prepare_fit_data,
    )
    from cbg_pump_settings import (
        CircadianBasis,
        DEFAULT_FASTING_LOOKBACK_MINUTES,
        DEFAULT_HARMONICS,
        DEFAULT_MIN_FASTING_SAMPLES,
        DEFAULT_TARGET_GLUCOSE_MG_DL,
        PUMP_SETTINGS_STORE_NAME,
        PumpSettingsError,
        derive_pump_settings,
        refusal_record,
    )
    from patient_data import load_patient_data, subject_csv_path


N_SUBJECTS = 25


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Derive hour-of-day basal, correction-factor and ICR profiles from "
            "fitted CBG response parameters. Retrospective research output; "
            "not for insulin dosing."
        )
    )
    parser.add_argument(
        "--data-dir",
        default=".",
        help="Directory containing 'CGM Records/' (default: current directory).",
    )
    parser.add_argument(
        "--parameters-dir",
        default=None,
        help=f"Fitted-parameter store (default: '{PARAMETER_STORE_NAME}').",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=f"Where to write settings (default: '{PUMP_SETTINGS_STORE_NAME}').",
    )
    parser.add_argument(
        "--patient",
        type=int,
        default=None,
        help="Derive settings for one subject only.",
    )
    parser.add_argument(
        "--harmonics",
        type=int,
        default=DEFAULT_HARMONICS,
        help=(
            "Fourier harmonics in each hour-of-day profile (default: "
            f"{DEFAULT_HARMONICS}). 1 gives a single daily cycle; 2 adds "
            "morning/evening asymmetry. More will overfit."
        ),
    )
    parser.add_argument(
        "--icr-prior-strength",
        type=float,
        default=None,
        help=(
            "Strength of the carbohydrate-ratio prior on the DAILY MEAN of the "
            "two gains (default: whatever the subject's fit used). The prior is read "
            "off the subject's own meal boluses, so at the default the mean ICR "
            "largely restates their existing pump setting. Pass 0 to make the "
            "mean ICR evidence rather than prior, and expect it to be noisy. "
            "The hour-of-day shape is never touched by this prior."
        ),
    )
    parser.add_argument(
        "--min-holdout-skill",
        type=float,
        default=0.0,
        help=(
            "Refuse subjects whose subject-level fit scores below this against "
            "a flat line on held-out days (default: 0.0, i.e. refuse anything "
            "that does not beat a flat line at all)."
        ),
    )
    parser.add_argument(
        "--fasting-lookback-minutes",
        type=float,
        default=DEFAULT_FASTING_LOOKBACK_MINUTES,
        help=(
            "Clear time required before a sample counts as fasting for the "
            f"basal profile (default: {DEFAULT_FASTING_LOOKBACK_MINUTES:g})."
        ),
    )
    parser.add_argument(
        "--min-fasting-samples",
        type=int,
        default=DEFAULT_MIN_FASTING_SAMPLES,
        help=(
            "Fasting samples an hour needs before a basal rate is reported "
            f"for it (default: {DEFAULT_MIN_FASTING_SAMPLES})."
        ),
    )
    parser.add_argument(
        "--target-glucose",
        type=float,
        default=DEFAULT_TARGET_GLUCOSE_MG_DL,
        help=(
            "Target glucose recorded with the settings, mg/dL (default: "
            f"{DEFAULT_TARGET_GLUCOSE_MG_DL:g}). Documents the dosing formula; "
            "nothing in the derivation depends on it."
        ),
    )
    return parser.parse_args()


def _dump(record: dict[str, Any]) -> str:
    """Serialise a record, refusing to write anything that is not valid JSON.

    ``allow_nan=False`` is the point.  By default ``json.dumps`` emits bare
    ``NaN`` and ``Infinity``, which are not JSON; a strict parser then
    rejects the whole file rather than the offending field, so a single
    non-finite number silently makes a subject's settings unreadable to some
    consumers.  Both values arise naturally here -- the flat limit of the
    shrinkage ladder is infinite, and a degenerate fit yields a NaN relative
    profile -- so failing loudly at the write is better than discovering it
    downstream.
    """
    return json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"


def read_fit_json(parameters_dir: Path, patient: int) -> dict[str, Any]:
    """Read a subject's raw fitting record as JSON.

    ``cbg_parameter_fitting.load_fit_record`` supplies everything needed to
    re-solve a fit -- parameters, window selection, reversion flag, prior
    strength and usability -- and is what the derivation builds on.  The raw
    record is still read alongside it for the two things ``FittedModel`` does
    not carry: the held-out metrics that gate generalisation, and the
    identifiability diagnostics that are propagated into the output.
    """
    path = optimized_parameters_path(parameters_dir, patient)
    if not path.is_file():
        raise FileNotFoundError(
            f"Fitted parameters not found: {path}. Run fit_cbg_model_parameters.py first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def derive_for_patient(patient: int, args: argparse.Namespace) -> dict[str, Any]:
    """Derive one subject's settings, returning a refusal record on failure.

    Every failure path produces a record rather than an exception, because a
    cohort run should not stop at the first subject whose fit was unusable --
    and because which subjects were refused, and why, is itself a result.

    The stored fit, not this script's defaults, decides how the model was
    configured: whether the reversion term was active, and which windows were
    selected.  ``load_fit_record`` exists to carry exactly that, and getting
    it wrong is not a small inaccuracy -- every fit in this cohort ran with
    ``use_reversion=False``, and re-solving with the reversion column on
    hands the solve a term that can absorb the whole post-meal excursion,
    driving the carbohydrate and insulin gains to zero and making a sound
    subject look unidentifiable.
    """
    parameters_dir = Path(args.parameters_dir or PARAMETER_STORE_NAME)
    try:
        fit = load_fit_record(parameters_dir, patient)
        record = read_fit_json(parameters_dir, patient)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as error:
        return refusal_record(patient, f"could not read fitted parameters: {error}")

    # Deliberately NOT gated on ``fit.is_usable`` here. That property is the
    # right conservative default for a general consumer, but it refuses any
    # fit not marked a clean success -- which in this cohort discards
    # subjects 10 and 15 over bounds hits on a shape and on the closed-loop
    # gain, while their carbohydrate and insulin sensitivities, the only two
    # quantities this stage re-solves, are sound. ``fit_record_gate`` inside
    # derive_pump_settings makes that narrower judgement, and the weaknesses
    # it lets through are reported as subject_level_caveats rather than
    # silently dropped.
    try:
        data = load_patient_data(args.data_dir, patient)
    except (FileNotFoundError, ValueError) as error:
        return refusal_record(patient, f"could not load subject record: {error}")

    try:
        prepared = prepare_fit_data(data, fit.selection)
    except (InsufficientMealDataError, ValueError) as error:
        return refusal_record(patient, f"could not rebuild response windows: {error}")

    icr_prior_strength = (
        args.icr_prior_strength
        if args.icr_prior_strength is not None
        else fit.icr_prior_strength
    )

    try:
        return derive_pump_settings(
            data,
            prepared,
            fit.parameters,
            patient,
            fit_record=record,
            basis=CircadianBasis(harmonics=args.harmonics),
            icr_prior_strength=icr_prior_strength,
            use_reversion=fit.use_reversion,
            target_glucose_mg_dl=args.target_glucose,
            fasting_lookback_minutes=args.fasting_lookback_minutes,
            min_fasting_samples=args.min_fasting_samples,
            min_holdout_skill=args.min_holdout_skill,
        )
    except PumpSettingsError as error:
        return refusal_record(patient, str(error))


def summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Cohort summary, written beside the per-subject files.

    Reports what was withheld as prominently as what was derived.  A run in
    which most correction factors were refused is the headline result of that
    run, not a footnote to it.
    """
    derived = [r for r in records if r.get("status") == "derived"]
    refused = [r for r in records if r.get("status") == "refused"]
    with_correction = [
        r for r in derived if r["settings_emitted"]["correction_factor"]
    ]
    flattened = [
        r for r in derived if r["circadian_fit"]["collapsed_to_flat_profile"]
    ]
    peak_ratios = [
        r["circadian_fit"]["insulin_sensitivity_peak_to_trough_ratio"]
        for r in derived
        if r["circadian_fit"]["insulin_sensitivity_peak_to_trough_ratio"] is not None
    ]
    return {
        "n_subjects": len(records),
        "n_derived": len(derived),
        "n_refused": len(refused),
        "n_with_correction_factor": len(with_correction),
        "n_correction_factor_withheld": len(derived) - len(with_correction),
        "n_collapsed_to_flat_profile": len(flattened),
        "median_hours_with_basal_estimate": (
            sorted(r["coverage"]["hours_with_basal_estimate"] for r in derived)[
                len(derived) // 2
            ]
            if derived
            else None
        ),
        "insulin_sensitivity_peak_to_trough_ratio": {
            "n": len(peak_ratios),
            "min": round(min(peak_ratios), 3) if peak_ratios else None,
            "median": (
                round(sorted(peak_ratios)[len(peak_ratios) // 2], 3)
                if peak_ratios
                else None
            ),
            "max": round(max(peak_ratios), 3) if peak_ratios else None,
            "note": (
                "Ratio of the highest to the lowest hourly insulin sensitivity. "
                "A value near 1.0 means no diurnal structure survived shrinkage "
                "for that subject."
            ),
        },
        "refusals": [
            {"patient": r["patient"], "reason": r["reason"]} for r in refused
        ],
        "correction_factor_withheld": [
            {
                "patient": r["patient"],
                "reason": r["settings_emitted"]["correction_factor_withheld_reason"],
            }
            for r in derived
            if not r["settings_emitted"]["correction_factor"]
        ],
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir or PUMP_SETTINGS_STORE_NAME)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.patient is not None:
        patients = [args.patient]
    else:
        patients = [
            n
            for n in range(1, N_SUBJECTS + 1)
            if subject_csv_path(args.data_dir, n).is_file()
        ]
        if not patients:
            raise SystemExit(
                f"No subject CSV files found under {args.data_dir!r}. "
                "See DATA.md for how to obtain the dataset."
            )

    records: list[dict[str, Any]] = []
    for patient in patients:
        record = derive_for_patient(patient, args)
        records.append(record)
        path = output_dir / f"Subject {patient}.json"
        path.write_text(_dump(record), encoding="utf-8")

        if record["status"] == "refused":
            print(f"Subject {patient:>2}: refused - {record['reason']}")
            continue
        fit = record["circadian_fit"]
        emitted = record["settings_emitted"]
        ratio = fit["insulin_sensitivity_peak_to_trough_ratio"]
        print(
            f"Subject {patient:>2}: "
            f"ISF {fit['mean_insulin_sensitivity_mg_dl_per_unit']:>6.2f} mg/dL/U, "
            f"peak/trough {ratio if ratio is not None else float('nan'):>5.2f} "
            f"(peak {fit['insulin_sensitivity_peak_hour']:02d}:00), "
            f"basal {record['coverage']['hours_with_basal_estimate']:>2}/24 h, "
            f"correction factor {'emitted' if emitted['correction_factor'] else 'WITHHELD'}"
        )

    if len(records) > 1:
        summary = summarise(records)
        summary_path = output_dir / "settings_summary.json"
        summary_path.write_text(_dump(summary), encoding="utf-8")
        print(
            f"\n{summary['n_derived']}/{summary['n_subjects']} subjects derived, "
            f"{summary['n_refused']} refused, "
            f"{summary['n_correction_factor_withheld']} with the correction "
            f"factor withheld.\nWrote {summary_path}"
        )


if __name__ == "__main__":
    main()
