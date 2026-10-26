"""Fit and persist subject-specific CBG response-model parameters.

The fitter uses the same meal-anchored prediction equation displayed by
``draw_daily_plot``.  It pools residuals from every available date for one
subject and minimises their root-mean-square error with bounded nonlinear
least squares.  It is a visual-comparison model only; its output must never be
used to calculate an insulin dose.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:  # Support both ``python AZTID/...`` and module use.
    from .cbg_model_analysis import GlucoseResponseParameters, _peaked_response
except ImportError:  # pragma: no cover - exercised when run as a file.
    from cbg_model_analysis import GlucoseResponseParameters, _peaked_response


PARAMETER_STORE_NAME = "Optimized CBG Model Parameters"
FIT_SCHEMA_VERSION = 1


class InsufficientMealDataError(ValueError):
    """Raised when a subject has no usable meal-anchored CGM trajectories."""


@dataclass(frozen=True)
class MealFitWindow:
    """Numeric inputs for one meal trajectory, prepared once before fitting."""

    elapsed_minutes: np.ndarray
    observed_glucose: np.ndarray
    baseline_glucose: float
    carbohydrate_grams: float
    bolus_elapsed_minutes: np.ndarray
    bolus_at_meal_minutes: np.ndarray
    bolus_units: np.ndarray
    basal_elapsed_minutes: np.ndarray
    basal_at_meal_minutes: np.ndarray
    basal_extra_units: np.ndarray


@dataclass(frozen=True)
class PreparedFitData:
    """All residual inputs for a single subject."""

    windows: tuple[MealFitWindow, ...]
    n_meals: int
    n_observations: int
    post_meal_window_minutes: float


# Optimisation coordinates use positive tails rather than raw durations.  This
# guarantees each duration remains greater than its fitted peak time.
_LOWER_BOUNDS = np.array([0.1, 1.0, 15.0, 30.0, 0.0, 20.0, 60.0])
_UPPER_BOUNDS = np.array([15.0, 150.0, 150.0, 360.0, 60.0, 180.0, 360.0])


def optimized_parameters_path(parameters_dir: Path | str, patient: int) -> Path:
    """Return the canonical JSON location for one subject's fitted values."""
    return Path(parameters_dir) / f"Subject {patient}.json"


def default_parameters_record(
    patient: int,
    *,
    reason: str | None = None,
) -> dict[str, Any]:
    """Build a serialisable record when fitting cannot identify a subject."""
    record: dict[str, Any] = {
        "schema_version": FIT_SCHEMA_VERSION,
        "patient": int(patient),
        "fit_status": "insufficient_meal_data" if reason else "not_fitted",
        "parameters": asdict(GlucoseResponseParameters()),
    }
    if reason:
        record["message"] = reason
    return record


def save_parameters_record(record: dict[str, Any], destination: Path | str) -> Path:
    """Write a human-readable fitting record and return its resolved path."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def load_optimized_parameters(parameters_dir: Path | str, patient: int) -> GlucoseResponseParameters:
    """Load validated fitted parameters for ``patient`` from the JSON store."""
    path = optimized_parameters_path(parameters_dir, patient)
    if not path.is_file():
        raise FileNotFoundError(
            f"Optimized response parameters not found: {path}. "
            "Run fit_cbg_model_parameters.py first, or pass --use-default-parameters."
        )
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        raw_parameters = record["parameters"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError(f"Invalid optimized-parameters file: {path}") from error
    if record.get("patient") != patient:
        raise ValueError(f"Optimized-parameters file is for patient {record.get('patient')}, not {patient}: {path}")
    allowed = {field.name for field in fields(GlucoseResponseParameters)}
    if set(raw_parameters) != allowed:
        raise ValueError(f"Optimized-parameters file has an unexpected parameter set: {path}")
    try:
        parameters = GlucoseResponseParameters(**{name: float(raw_parameters[name]) for name in allowed})
        _validate_parameters(parameters)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Optimized-parameters file contains invalid values: {path}") from error
    return parameters


def _validate_parameters(parameters: GlucoseResponseParameters) -> None:
    values = np.asarray(list(asdict(parameters).values()), dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("parameters must all be finite")
    if parameters.carb_sensitivity < 0 or parameters.insulin_sensitivity < 0:
        raise ValueError("response sensitivities must not be negative")
    _peaked_response(0.0, parameters.food_peak_minutes, parameters.food_duration_minutes)
    _peaked_response(0.0, parameters.insulin_peak_minutes, parameters.insulin_duration_minutes)
    if parameters.iob_duration_minutes <= 0 or parameters.post_meal_window_minutes <= 0:
        raise ValueError("IOB and post-meal windows must be positive")


def _parameters_from_vector(values: np.ndarray, post_meal_window_minutes: float) -> GlucoseResponseParameters:
    carb, insulin, food_peak, food_tail, bolus_delay, insulin_peak, insulin_tail = values
    return GlucoseResponseParameters(
        carb_sensitivity=float(carb),
        insulin_sensitivity=float(insulin),
        food_peak_minutes=float(food_peak),
        food_duration_minutes=float(food_peak + food_tail),
        bolus_delay_minutes=float(bolus_delay),
        insulin_peak_minutes=float(insulin_peak),
        insulin_duration_minutes=float(insulin_peak + insulin_tail),
        # IOB does not contribute to the glucose prediction.  Keep it aligned
        # with the fitted insulin-action duration for consistent reporting.
        iob_duration_minutes=float(insulin_peak + insulin_tail),
        post_meal_window_minutes=float(post_meal_window_minutes),
    )


def _vector_from_parameters(parameters: GlucoseResponseParameters) -> np.ndarray:
    return np.array([
        parameters.carb_sensitivity,
        parameters.insulin_sensitivity,
        parameters.food_peak_minutes,
        parameters.food_duration_minutes - parameters.food_peak_minutes,
        parameters.bolus_delay_minutes,
        parameters.insulin_peak_minutes,
        parameters.insulin_duration_minutes - parameters.insulin_peak_minutes,
    ])


def prepare_fit_data(
    data: pd.DataFrame,
    post_meal_window_minutes: float = GlucoseResponseParameters().post_meal_window_minutes,
) -> PreparedFitData:
    """Compile all-day meal trajectories into numeric arrays for fitting.

    This deliberately matches ``post_meal_model_predictions``: a path is
    anchored to the observed glucose at each carbohydrate entry and includes
    the change in action from all nearby bolus and basal doses.  The anchor
    point is omitted from the residual because it is zero by construction.
    """
    required = {"EventDateTime", "CGM", "date"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"data is missing required column(s): {', '.join(sorted(missing))}")
    if post_meal_window_minutes <= 0:
        raise ValueError("post_meal_window_minutes must be positive")

    ordered = data.sort_values("EventDateTime").copy()
    ordered["CGM"] = pd.to_numeric(ordered["CGM"], errors="coerce")
    times = ordered["EventDateTime"].to_numpy(dtype="datetime64[ns]")
    cgm = ordered["CGM"].to_numpy(dtype=float)

    def events(column: str, *, allow_zero: bool = False) -> tuple[np.ndarray, np.ndarray]:
        if column not in ordered:
            return np.array([], dtype="datetime64[ns]"), np.array([], dtype=float)
        values = pd.to_numeric(ordered[column], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(values) & (values >= 0 if allow_zero else values > 0)
        return times[valid], values[valid]

    bolus_times, bolus_units = events("TotalBolusInsulinDelivered")
    basal_times, basal_rates = events("Basal", allow_zero=True)
    reference_basal = float(np.median(basal_rates)) if basal_rates.size else 0.0
    basal_extra_units = (basal_rates - reference_basal) * 5.0 / 60.0

    if "CarbSize" not in ordered:
        raise InsufficientMealDataError("The record has no CarbSize column, so no meal trajectories can be fitted.")
    carbs = pd.to_numeric(ordered["CarbSize"], errors="coerce").to_numpy(dtype=float)
    meal_indices = np.flatnonzero(np.isfinite(carbs) & (carbs > 0) & np.isfinite(cgm))
    if not meal_indices.size:
        raise InsufficientMealDataError("No positive CarbSize entries with a CGM reading were found.")

    # This is the largest history window permitted by the parameter bounds.
    # Keeping all potentially active events makes the residual continuous as
    # fitted durations change, while response kernels set inactive effects to 0.
    max_action_minutes = float(_UPPER_BOUNDS[4] + _UPPER_BOUNDS[5] + _UPPER_BOUNDS[6])
    windows: list[MealFitWindow] = []
    n_observations = 0
    day_values = ordered["date"].to_numpy()
    for meal_index in meal_indices:
        meal_time = times[meal_index]
        same_day = day_values == day_values[meal_index]
        elapsed_all = (times - meal_time).astype("timedelta64[ns]").astype(np.float64) / 60_000_000_000.0
        in_window = same_day & (elapsed_all > 0) & (elapsed_all <= post_meal_window_minutes) & np.isfinite(cgm)
        if not np.any(in_window):
            continue
        elapsed = elapsed_all[in_window]
        observed = cgm[in_window]

        start_time = meal_time - np.timedelta64(int(max_action_minutes * 60), "s")
        end_time = meal_time + np.timedelta64(int(post_meal_window_minutes * 60), "s")
        bolus_start = int(np.searchsorted(bolus_times, start_time, side="left"))
        bolus_end = int(np.searchsorted(bolus_times, end_time, side="right"))
        nearby_bolus_times = bolus_times[bolus_start:bolus_end]
        nearby_bolus_units = bolus_units[bolus_start:bolus_end]
        bolus_at_meal = (meal_time - nearby_bolus_times).astype("timedelta64[ns]").astype(np.float64) / 60_000_000_000.0
        bolus_elapsed = elapsed[:, None] + bolus_at_meal[None, :]

        basal_start = int(np.searchsorted(basal_times, start_time, side="left"))
        basal_end = int(np.searchsorted(basal_times, end_time, side="right"))
        nearby_basal_times = basal_times[basal_start:basal_end]
        nearby_basal_extra = basal_extra_units[basal_start:basal_end]
        basal_at_meal = (meal_time - nearby_basal_times).astype("timedelta64[ns]").astype(np.float64) / 60_000_000_000.0
        basal_elapsed = elapsed[:, None] + basal_at_meal[None, :]

        windows.append(MealFitWindow(
            elapsed_minutes=elapsed,
            observed_glucose=observed,
            baseline_glucose=float(cgm[meal_index]),
            carbohydrate_grams=float(carbs[meal_index]),
            bolus_elapsed_minutes=bolus_elapsed,
            bolus_at_meal_minutes=bolus_at_meal,
            bolus_units=nearby_bolus_units,
            basal_elapsed_minutes=basal_elapsed,
            basal_at_meal_minutes=basal_at_meal,
            basal_extra_units=nearby_basal_extra,
        ))
        n_observations += len(observed)
    if not windows:
        raise InsufficientMealDataError("No post-meal CGM observations were available within the fitting window.")
    return PreparedFitData(tuple(windows), len(windows), n_observations, float(post_meal_window_minutes))


def residuals_for_parameters(prepared: PreparedFitData, parameters: GlucoseResponseParameters) -> np.ndarray:
    """Return model-prediction residuals for all prepared meal observations."""
    residuals: list[np.ndarray] = []
    for window in prepared.windows:
        food_effect = parameters.carb_sensitivity * window.carbohydrate_grams * _peaked_response(
            window.elapsed_minutes, parameters.food_peak_minutes, parameters.food_duration_minutes
        )
        bolus_effect = np.zeros_like(window.elapsed_minutes)
        if window.bolus_units.size:
            action = _peaked_response(
                window.bolus_elapsed_minutes - parameters.bolus_delay_minutes,
                parameters.insulin_peak_minutes,
                parameters.insulin_duration_minutes,
            )
            action_at_meal = _peaked_response(
                window.bolus_at_meal_minutes - parameters.bolus_delay_minutes,
                parameters.insulin_peak_minutes,
                parameters.insulin_duration_minutes,
            )
            bolus_effect = -parameters.insulin_sensitivity * np.sum(
                (action - action_at_meal[None, :]) * window.bolus_units[None, :], axis=1
            )
        basal_effect = np.zeros_like(window.elapsed_minutes)
        if window.basal_extra_units.size:
            action = _peaked_response(
                window.basal_elapsed_minutes - parameters.bolus_delay_minutes,
                parameters.insulin_peak_minutes,
                parameters.insulin_duration_minutes,
            )
            action_at_meal = _peaked_response(
                window.basal_at_meal_minutes - parameters.bolus_delay_minutes,
                parameters.insulin_peak_minutes,
                parameters.insulin_duration_minutes,
            )
            basal_effect = -parameters.insulin_sensitivity * np.sum(
                (action - action_at_meal[None, :]) * window.basal_extra_units[None, :], axis=1
            )
        prediction = window.baseline_glucose + food_effect + bolus_effect + basal_effect
        residuals.append(prediction - window.observed_glucose)
    return np.concatenate(residuals)


def parameter_metrics(prepared: PreparedFitData, parameters: GlucoseResponseParameters) -> dict[str, float | int]:
    """Return pooled pointwise error metrics for a prepared subject."""
    errors = residuals_for_parameters(prepared, parameters)
    return {
        "n": int(errors.size),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
    }


def fit_glucose_response_parameters(
    data: pd.DataFrame,
    post_meal_window_minutes: float = GlucoseResponseParameters().post_meal_window_minutes,
    max_nfev: int = 250,
) -> tuple[GlucoseResponseParameters, dict[str, Any]]:
    """Fit identifiable response parameters using pooled all-day RMS residuals."""
    try:
        from scipy.optimize import least_squares
    except ImportError as error:  # pragma: no cover - depends on user environment.
        raise RuntimeError("Fitting requires scipy. Install it in the Python environment used for this project.") from error
    if max_nfev <= 0:
        raise ValueError("max_nfev must be positive")
    prepared = prepare_fit_data(data, post_meal_window_minutes)
    defaults = GlucoseResponseParameters(post_meal_window_minutes=post_meal_window_minutes)
    initial = np.clip(_vector_from_parameters(defaults), _LOWER_BOUNDS, _UPPER_BOUNDS)

    result = least_squares(
        lambda vector: residuals_for_parameters(prepared, _parameters_from_vector(vector, prepared.post_meal_window_minutes)),
        x0=initial,
        bounds=(_LOWER_BOUNDS, _UPPER_BOUNDS),
        method="trf",
        x_scale="jac",
        max_nfev=max_nfev,
    )
    parameters = _parameters_from_vector(result.x, prepared.post_meal_window_minutes)
    metadata: dict[str, Any] = {
        "fit_status": "success" if result.success else "max_evaluations_reached",
        "optimizer_message": str(result.message),
        "optimizer_evaluations": int(result.nfev),
        "n_meals": prepared.n_meals,
        "metrics_before": parameter_metrics(prepared, defaults),
        "metrics_after": parameter_metrics(prepared, parameters),
        "objective": "pooled pointwise post-meal CGM residuals, minimized with nonlinear least squares (RMSE)",
        "fitted_parameters": [
            "carb_sensitivity", "insulin_sensitivity", "food_peak_minutes", "food_duration_minutes",
            "bolus_delay_minutes", "insulin_peak_minutes", "insulin_duration_minutes",
        ],
        "fixed_or_derived_parameters": {
            "post_meal_window_minutes": "fixed evaluation window",
            "iob_duration_minutes": "set equal to fitted insulin_duration_minutes; it does not affect glucose predictions",
        },
    }
    return parameters, metadata
