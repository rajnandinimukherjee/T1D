"""Simple, inspectable CBG response and insulin-on-board (IOB) modelling.

The functions in this module return data and predictions only.  Plot rendering
lives in :mod:`visualization_plots`, and ``generate_iob_analysis.py`` provides
the command-line analysis/export workflow.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


SAMPLE_MINUTES = 5


@dataclass(frozen=True)
class GlucoseResponseParameters:
    """Interpretable parameters for the illustrative CBG meal/insulin model.

    The output is appropriate for visual comparison with CGM/CBG records, not
    insulin dosing.  ``carb_sensitivity`` is the meal-rise peak in mg/dL per
    gram carbohydrate; ``insulin_sensitivity`` is the maximum fall in mg/dL
    per unit insulin.  Basal values are treated as units/hour.
    """

    carb_sensitivity: float = 3.0
    insulin_sensitivity: float = 35.0
    food_peak_minutes: float = 60.0
    food_duration_minutes: float = 240.0
    bolus_delay_minutes: float = 10.0
    insulin_peak_minutes: float = 75.0
    insulin_duration_minutes: float = 300.0
    iob_duration_minutes: float = 300.0
    post_meal_window_minutes: float = 240.0


def _peaked_response(
    elapsed_minutes: np.ndarray | pd.Series | float,
    peak_minutes: float,
    duration_minutes: float,
) -> np.ndarray:
    """Return a unit-height, smooth rise-and-fall response curve."""
    if peak_minutes <= 0 or duration_minutes <= peak_minutes:
        raise ValueError(
            "duration_minutes must be greater than peak_minutes, both positive")
    elapsed = np.asarray(elapsed_minutes, dtype=float)
    scaled = np.clip(elapsed / peak_minutes, 0, None)
    response = scaled**2 * np.exp(2 - 2 * scaled)
    return np.where((elapsed >= 0) & (elapsed <= duration_minutes), response, 0.0)


def g_food(
    elapsed_minutes: np.ndarray | pd.Series | float,
    carbohydrate_grams: float,
    parameters: GlucoseResponseParameters = GlucoseResponseParameters(),
) -> np.ndarray:
    """Meal contribution ``g_food(t)`` in mg/dL for one carbohydrate event."""
    carbs = max(float(carbohydrate_grams), 0.0)
    return parameters.carb_sensitivity * carbs * _peaked_response(
        elapsed_minutes, parameters.food_peak_minutes, parameters.food_duration_minutes
    )


def g_insulin_bolus(
    elapsed_minutes: np.ndarray | pd.Series | float,
    bolus_units: float,
    parameters: GlucoseResponseParameters = GlucoseResponseParameters(),
) -> np.ndarray:
    """Glucose change (mg/dL) due to one bolus; insulin's effect is negative."""
    shifted_time = np.asarray(
        elapsed_minutes, dtype=float) - parameters.bolus_delay_minutes
    return -parameters.insulin_sensitivity * max(float(bolus_units), 0.0) * _peaked_response(
        shifted_time, parameters.insulin_peak_minutes, parameters.insulin_duration_minutes
    )


def g_insulin_basal(
    elapsed_minutes: np.ndarray | pd.Series | float,
    basal_rate_units_per_hour: float,
    reference_basal_rate_units_per_hour: float,
    interval_minutes: float = SAMPLE_MINUTES,
    parameters: GlucoseResponseParameters = GlucoseResponseParameters(),
) -> np.ndarray:
    """Glucose change from one basal-rate interval relative to usual basal."""
    extra_units = (float(basal_rate_units_per_hour) -
                   float(reference_basal_rate_units_per_hour))
    extra_units *= float(interval_minutes) / 60.0
    shifted_time = np.asarray(
        elapsed_minutes, dtype=float) - parameters.bolus_delay_minutes
    return -parameters.insulin_sensitivity * extra_units * _peaked_response(
        shifted_time, parameters.insulin_peak_minutes, parameters.insulin_duration_minutes
    )


def g_insulin(
    elapsed_minutes: np.ndarray | pd.Series | float,
    bolus_units: float = 0.0,
    basal_rate_units_per_hour: float = 0.0,
    reference_basal_rate_units_per_hour: float = 0.0,
    basal_interval_minutes: float = SAMPLE_MINUTES,
    parameters: GlucoseResponseParameters = GlucoseResponseParameters(),
) -> np.ndarray:
    """Combined insulin response ``g_insulin(t)`` for a bolus and basal interval."""
    return g_insulin_bolus(elapsed_minutes, bolus_units, parameters) + g_insulin_basal(
        elapsed_minutes,
        basal_rate_units_per_hour,
        reference_basal_rate_units_per_hour,
        basal_interval_minutes,
        parameters,
    )


def iob_fraction(
    elapsed_minutes: np.ndarray | pd.Series | float,
    duration_minutes: float,
) -> np.ndarray:
    """Fraction of a delivered dose still on board, smoothly decaying to zero."""
    if duration_minutes <= 0:
        raise ValueError("iob_duration_minutes must be positive")
    elapsed = np.asarray(elapsed_minutes, dtype=float)
    fraction_elapsed = np.clip(elapsed / duration_minutes, 0, 1)
    remaining = 1 - 3 * fraction_elapsed**2 + 2 * fraction_elapsed**3
    return np.where((elapsed >= 0) & (elapsed <= duration_minutes), remaining, 0.0)


def _numeric_event_rows(data: pd.DataFrame, column: str, positive_only: bool = True) -> pd.DataFrame:
    """Return event rows with a numeric copy of an optional source column."""
    if column not in data.columns:
        return data.iloc[0:0].copy()
    rows = data.copy()
    rows[column] = pd.to_numeric(rows[column], errors="coerce")
    rows = rows.dropna(subset=[column])
    return rows[rows[column].gt(0)] if positive_only else rows


def add_iob_column(
    data: pd.DataFrame,
    parameters: GlucoseResponseParameters = GlucoseResponseParameters(),
) -> pd.DataFrame:
    """Return a timestamp-sorted copy of ``data`` with ``IOB`` in insulin units.

    IOB sums the remaining portions of positive boluses and five-minute basal
    doses.  Each ``Basal`` value is assumed to be units/hour; source data are
    not modified.
    """
    if "EventDateTime" not in data.columns:
        raise ValueError("data is missing required column: EventDateTime")
    result = data.sort_values("EventDateTime").copy()
    times = result["EventDateTime"].to_numpy(dtype="datetime64[ns]")
    bolus_iob = np.zeros(len(result), dtype=float)
    basal_iob = np.zeros(len(result), dtype=float)

    def accumulate(dose_times: pd.Series, doses: pd.Series, destination: np.ndarray) -> None:
        for dose_time, dose in zip(dose_times, doses, strict=True):
            start = int(np.searchsorted(
                times, np.datetime64(dose_time), side="left"))
            end_time = dose_time + \
                pd.Timedelta(minutes=parameters.iob_duration_minutes)
            end = int(np.searchsorted(
                times, np.datetime64(end_time), side="right"))
            elapsed = (result["EventDateTime"].iloc[start:end] -
                       dose_time).dt.total_seconds().to_numpy() / 60.0
            destination[start:end] += float(dose) * iob_fraction(
                elapsed, parameters.iob_duration_minutes)

    boluses = _numeric_event_rows(result, "TotalBolusInsulinDelivered")
    if not boluses.empty:
        accumulate(boluses["EventDateTime"],
                   boluses["TotalBolusInsulinDelivered"], bolus_iob)
    basal = _numeric_event_rows(result, "Basal", positive_only=False)
    basal = basal[basal["Basal"].ge(0)]
    if not basal.empty:
        accumulate(basal["EventDateTime"], basal["Basal"]
                   * SAMPLE_MINUTES / 60.0, basal_iob)

    result["IOB_bolus"] = bolus_iob
    result["IOB_basal"] = basal_iob
    result["IOB"] = bolus_iob + basal_iob
    return result


def _label_bolus_with_food(boluses: pd.DataFrame) -> pd.DataFrame:
    """Mark a bolus as meal-linked when either food field is positive."""
    labelled = boluses.copy()
    with_food = pd.Series(False, index=labelled.index)
    for column in ("CarbSize", "FoodDelivered"):
        if column in labelled.columns:
            with_food |= pd.to_numeric(
                labelled[column], errors="coerce").fillna(0).gt(0)
    labelled["bolus_with_food"] = with_food
    return labelled


def post_meal_model_predictions(
    day: pd.DataFrame,
    parameters: GlucoseResponseParameters = GlucoseResponseParameters(),
    insulin_history: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return IOB-aware, meal-anchored CBG predictions over each meal window.

    The returned ``g_insulin`` is the sum of ``g_basal``,
    ``g_bolus_with_food``, ``g_bolus_without_food`` (for example a correction),
    and ``g_iob``.  ``g_iob`` is the continuing *glucose effect* of boluses
    delivered before this meal; ``IOB``/``IOB_bolus``/``IOB_basal`` are the
    corresponding remaining insulin amounts in units at each timestamp.
    """
    required = {"EventDateTime", "CGM"}
    missing = required.difference(day.columns)
    if missing:
        raise ValueError(f"day is missing required column(s): {
                         ', '.join(sorted(missing))}")

    ordered = day.sort_values("EventDateTime").copy()
    ordered["CGM"] = pd.to_numeric(ordered["CGM"], errors="coerce")
    history = (insulin_history if insulin_history is not None else ordered).sort_values(
        "EventDateTime").copy()
    if not {"IOB", "IOB_bolus", "IOB_basal"}.issubset(history.columns):
        history = add_iob_column(history, parameters)
    meals = _numeric_event_rows(ordered, "CarbSize")
    if meals.empty:
        return pd.DataFrame(columns=[
            "EventDateTime", "meal_time", "baseline_glucose", "IOB", "IOB_bolus", "IOB_basal",
            "g_food", "g_basal", "g_bolus_with_food", "g_bolus_without_food", "g_iob", "g_insulin", "prediction",
        ])

    boluses = _label_bolus_with_food(
        _numeric_event_rows(history, "TotalBolusInsulinDelivered"))
    basal = _numeric_event_rows(history, "Basal", positive_only=False)
    basal = basal[basal["Basal"].ge(0)]
    reference_basal = float(
        basal["Basal"].median()) if not basal.empty else 0.0
    rows: list[pd.DataFrame] = []
    for meal in meals.itertuples(index=False):
        meal_time = meal.EventDateTime
        baseline = float(meal.CGM)
        window_end = meal_time + \
            pd.Timedelta(minutes=parameters.post_meal_window_minutes)
        trajectory = ordered[ordered["EventDateTime"].between(
            meal_time, window_end, inclusive="both")][["EventDateTime"]].copy()
        trajectory = trajectory.merge(
            history[["EventDateTime", "IOB", "IOB_bolus", "IOB_basal"]], on="EventDateTime", how="left"
        )
        if trajectory.empty or not np.isfinite(baseline):
            continue
        elapsed = (trajectory["EventDateTime"] -
                   meal_time).dt.total_seconds().to_numpy() / 60.0
        food_effect = g_food(elapsed, meal.CarbSize, parameters)

        meal_bolus_effect = np.zeros_like(elapsed)
        correction_bolus_effect = np.zeros_like(elapsed)
        iob_effect = np.zeros_like(elapsed)
        action_start = meal_time - \
            pd.Timedelta(minutes=parameters.insulin_duration_minutes +
                         parameters.bolus_delay_minutes)
        nearby_boluses = boluses[boluses["EventDateTime"].between(
            action_start, window_end, inclusive="both")]
        for _, bolus in nearby_boluses.iterrows():
            bolus_elapsed = (
                trajectory["EventDateTime"] - bolus["EventDateTime"]).dt.total_seconds().to_numpy() / 60.0
            bolus_delta = g_insulin_bolus(
                bolus_elapsed, bolus["TotalBolusInsulinDelivered"], parameters)
            bolus_delta -= g_insulin_bolus(
                (meal_time - bolus["EventDateTime"]).total_seconds() / 60.0,
                bolus["TotalBolusInsulinDelivered"],
                parameters,
            )
            if bolus["EventDateTime"] < meal_time:
                iob_effect += bolus_delta
            elif bool(bolus["bolus_with_food"]):
                meal_bolus_effect += bolus_delta
            else:
                correction_bolus_effect += bolus_delta

        basal_effect = np.zeros_like(elapsed)
        nearby_basal = basal[basal["EventDateTime"].between(
            action_start, window_end, inclusive="both")]
        for basal_event in nearby_basal.itertuples(index=False):
            basal_elapsed = (
                trajectory["EventDateTime"] - basal_event.EventDateTime).dt.total_seconds().to_numpy() / 60.0
            basal_effect += g_insulin_basal(
                basal_elapsed, basal_event.Basal, reference_basal, parameters=parameters)
            basal_effect -= g_insulin_basal(
                (meal_time - basal_event.EventDateTime).total_seconds() / 60.0,
                basal_event.Basal,
                reference_basal,
                parameters=parameters,
            )

        insulin_effect = basal_effect + meal_bolus_effect + \
            correction_bolus_effect + iob_effect
        trajectory["meal_time"] = meal_time
        trajectory["baseline_glucose"] = baseline
        trajectory["g_food"] = food_effect
        trajectory["g_basal"] = basal_effect
        trajectory["g_bolus_with_food"] = meal_bolus_effect
        trajectory["g_bolus_without_food"] = correction_bolus_effect
        trajectory["g_iob"] = iob_effect
        trajectory["g_insulin"] = insulin_effect
        trajectory["prediction"] = baseline + food_effect + insulin_effect
        rows.append(trajectory)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def post_meal_prediction_metrics(predictions: pd.DataFrame, day: pd.DataFrame) -> dict[str, float | int]:
    """Return post-meal pointwise MAE/RMSE, excluding the anchored meal point."""
    if predictions.empty:
        return {"n": 0, "mae": np.nan, "rmse": np.nan}
    observed = day[["EventDateTime", "CGM"]].copy()
    observed["CGM"] = pd.to_numeric(observed["CGM"], errors="coerce")
    comparison = predictions.merge(observed, on="EventDateTime", how="inner")
    comparison = comparison[comparison["EventDateTime"].ne(
        comparison["meal_time"])].dropna(subset=["prediction", "CGM"])
    if comparison.empty:
        return {"n": 0, "mae": np.nan, "rmse": np.nan}
    error = comparison["prediction"] - comparison["CGM"]
    return {"n": int(len(error)), "mae": float(error.abs().mean()), "rmse": float(np.sqrt(np.mean(np.square(error))))}
