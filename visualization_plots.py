"""Plotting routines for AZT1D CGM visualisations.

These functions accept loaded DataFrames and write figures; loading lives in
``patient_data.py`` so the same data preparation can be shared by analyses.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

# These functions write files and should also work on servers without a display.
matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


HYPERGLYCEMIA = 180
HYPOGLYCEMIA = 70
SAMPLE_MINUTES = 5


@dataclass(frozen=True)
class GlucoseResponseParameters:
    """Interpretable parameters for the illustrative meal/insulin model.

    The model is deliberately a *response* model, not a dosing algorithm.  Its
    output is useful for visual comparison with CGM data, but its default
    values are population-level starting values and must be fitted and
    clinically reviewed before any individual use.

    ``carb_sensitivity`` is the meal-rise peak in mg/dL per gram carbohydrate;
    ``insulin_sensitivity`` is the maximum fall in mg/dL per unit insulin.
    The peak/duration parameters are minutes after the event.  Basal entries
    are interpreted as units/hour and only their departure from the day's
    median rate is modelled; a stable basal rate is absorbed into the starting
    glucose and therefore has no artificial effect on the overlay.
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
    """Return a unit-height, smooth rise-and-fall response curve.

    The gamma-shaped curve is zero at the event, equals one at ``peak_minutes``
    and is truncated at ``duration_minutes``.  It is intentionally simple and
    avoids pretending that CGM data identify a detailed physiological model.
    """
    if peak_minutes <= 0 or duration_minutes <= peak_minutes:
        raise ValueError("duration_minutes must be greater than peak_minutes, both positive")
    elapsed = np.asarray(elapsed_minutes, dtype=float)
    scaled = np.clip(elapsed / peak_minutes, 0, None)
    # A squared gamma shape avoids an implausibly abrupt CGM excursion in the
    # first few minutes while retaining an interpretable peak time.
    response = scaled**2 * np.exp(2 - 2 * scaled)  # maximum of one at scaled == 1
    return np.where((elapsed >= 0) & (elapsed <= duration_minutes), response, 0.0)


def g_food(
    elapsed_minutes: np.ndarray | pd.Series | float,
    carbohydrate_grams: float,
    parameters: GlucoseResponseParameters = GlucoseResponseParameters(),
) -> np.ndarray:
    """Glucose rise (mg/dL) due to one meal after ``elapsed_minutes``.

    ``g_food(t) = carb_sensitivity * carbs * h_food(t)``, where ``h_food`` is
    a smooth absorption curve.  The function returns the meal contribution,
    not an absolute glucose concentration.
    """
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
    shifted_time = np.asarray(elapsed_minutes, dtype=float) - parameters.bolus_delay_minutes
    return -parameters.insulin_sensitivity * max(float(bolus_units), 0.0) * _peaked_response(
        shifted_time,
        parameters.insulin_peak_minutes,
        parameters.insulin_duration_minutes,
    )


def g_insulin_basal(
    elapsed_minutes: np.ndarray | pd.Series | float,
    basal_rate_units_per_hour: float,
    reference_basal_rate_units_per_hour: float,
    interval_minutes: float = SAMPLE_MINUTES,
    parameters: GlucoseResponseParameters = GlucoseResponseParameters(),
) -> np.ndarray:
    """Glucose change from one short basal-rate interval relative to baseline.

    A basal rate is represented as small five-minute insulin doses.  Its usual
    (reference) rate has zero contribution because it is already reflected in
    the event's starting CGM value.  This makes the basal component interpretable
    without estimating endogenous glucose production.
    """
    extra_units = (float(basal_rate_units_per_hour) - float(reference_basal_rate_units_per_hour))
    extra_units *= float(interval_minutes) / 60.0
    shifted_time = np.asarray(elapsed_minutes, dtype=float) - parameters.bolus_delay_minutes
    return -parameters.insulin_sensitivity * extra_units * _peaked_response(
        shifted_time,
        parameters.insulin_peak_minutes,
        parameters.insulin_duration_minutes,
    )


def g_insulin(
    elapsed_minutes: np.ndarray | pd.Series | float,
    bolus_units: float = 0.0,
    basal_rate_units_per_hour: float = 0.0,
    reference_basal_rate_units_per_hour: float = 0.0,
    basal_interval_minutes: float = SAMPLE_MINUTES,
    parameters: GlucoseResponseParameters = GlucoseResponseParameters(),
) -> np.ndarray:
    """Combined insulin response ``g_insulin(t)`` for a bolus and basal interval.

    For an event at time zero,
    ``g_insulin(t) = g_bolus(t) + g_basal(t)``.  Repeated calls for each basal
    interval produce the response to a time-varying basal schedule.
    """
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
    """Return the fraction of a delivered insulin dose still on board.

    This is a simple, smooth approximation: a dose is fully active in the IOB
    accounting at delivery and falls to zero at ``duration_minutes``.  It is a
    mass-in-body estimate in insulin units, distinct from the delayed
    glucose-lowering action curve used by :func:`g_insulin`.
    """
    if duration_minutes <= 0:
        raise ValueError("iob_duration_minutes must be positive")
    elapsed = np.asarray(elapsed_minutes, dtype=float)
    fraction_elapsed = np.clip(elapsed / duration_minutes, 0, 1)
    remaining = 1 - 3 * fraction_elapsed**2 + 2 * fraction_elapsed**3
    return np.where((elapsed >= 0) & (elapsed <= duration_minutes), remaining, 0.0)


def _numeric_event_rows(day: pd.DataFrame, column: str, positive_only: bool = True) -> pd.DataFrame:
    """Return event rows with a numeric copy of an optional source column."""
    if column not in day.columns:
        return day.iloc[0:0].copy()
    rows = day.copy()
    rows[column] = pd.to_numeric(rows[column], errors="coerce")
    rows = rows.dropna(subset=[column])
    return rows[rows[column].gt(0)] if positive_only else rows


def add_iob_column(
    data: pd.DataFrame,
    parameters: GlucoseResponseParameters = GlucoseResponseParameters(),
) -> pd.DataFrame:
    """Return ``data`` with ``IOB`` (units) at every timestamp.

    IOB is the sum of remaining amounts from every positive
    ``TotalBolusInsulinDelivered`` event and from five-minute basal doses
    (``Basal`` in units/hour).  Each dose decays smoothly to zero over
    ``iob_duration_minutes``; the default is 300 minutes.  The source frame is
    left unchanged so callers can choose whether to export the augmented data.
    """
    if "EventDateTime" not in data.columns:
        raise ValueError("data is missing required column: EventDateTime")
    result = data.sort_values("EventDateTime").copy()
    times = result["EventDateTime"].to_numpy(dtype="datetime64[ns]")
    iob = np.zeros(len(result), dtype=float)

    def accumulate(dose_times: pd.Series, doses: pd.Series) -> None:
        for dose_time, dose in zip(dose_times, doses, strict=True):
            start = int(np.searchsorted(times, np.datetime64(dose_time), side="left"))
            end_time = dose_time + pd.Timedelta(minutes=parameters.iob_duration_minutes)
            end = int(np.searchsorted(times, np.datetime64(end_time), side="right"))
            elapsed = (result["EventDateTime"].iloc[start:end] - dose_time).dt.total_seconds().to_numpy() / 60.0
            iob[start:end] += float(dose) * iob_fraction(elapsed, parameters.iob_duration_minutes)

    boluses = _numeric_event_rows(result, "TotalBolusInsulinDelivered")
    if not boluses.empty:
        accumulate(boluses["EventDateTime"], boluses["TotalBolusInsulinDelivered"])

    basal = _numeric_event_rows(result, "Basal", positive_only=False)
    basal = basal[basal["Basal"].ge(0)]
    if not basal.empty:
        basal_doses = basal["Basal"] * SAMPLE_MINUTES / 60.0
        accumulate(basal["EventDateTime"], basal_doses)

    result["IOB"] = iob
    return result


def post_meal_model_predictions(
    day: pd.DataFrame,
    parameters: GlucoseResponseParameters = GlucoseResponseParameters(),
    insulin_history: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Predict short post-meal trajectories, anchored to observed meal CGM.

    Each prediction starts at the recorded CGM at a meal, adds ``g_food``, and
    adds the *change* in insulin action from every recent bolus and basal dose.
    Thus prior insulin on board (IOB) continues to affect the curve after the
    meal while preserving the known meal-time CGM value.  Pass the complete
    subject record as ``insulin_history`` to retain doses from the previous
    day; otherwise ``day`` is used as the available history.
    """
    required = {"EventDateTime", "CGM"}
    missing = required.difference(day.columns)
    if missing:
        raise ValueError(f"day is missing required column(s): {', '.join(sorted(missing))}")

    ordered = day.sort_values("EventDateTime").copy()
    ordered["CGM"] = pd.to_numeric(ordered["CGM"], errors="coerce")
    history = insulin_history if insulin_history is not None else ordered
    history = history.sort_values("EventDateTime").copy()
    if "IOB" not in history.columns:
        history = add_iob_column(history, parameters)
    meals = _numeric_event_rows(ordered, "CarbSize")
    if meals.empty:
        return pd.DataFrame(
            columns=["EventDateTime", "meal_time", "baseline_glucose", "IOB", "g_food", "g_insulin", "prediction"]
        )

    boluses = _numeric_event_rows(history, "TotalBolusInsulinDelivered")
    basal = _numeric_event_rows(history, "Basal", positive_only=False)
    basal = basal[basal["Basal"].ge(0)]
    reference_basal = float(basal["Basal"].median()) if not basal.empty else 0.0
    rows: list[pd.DataFrame] = []
    for meal in meals.itertuples(index=False):
        meal_time = meal.EventDateTime
        baseline = float(meal.CGM)
        window_end = meal_time + pd.Timedelta(minutes=parameters.post_meal_window_minutes)
        trajectory = ordered[
            ordered["EventDateTime"].between(meal_time, window_end, inclusive="both")
        ][["EventDateTime"]].copy()
        trajectory = trajectory.merge(
            history[["EventDateTime", "IOB"]], on="EventDateTime", how="left"
        )
        if trajectory.empty or not np.isfinite(baseline):
            continue
        elapsed = (trajectory["EventDateTime"] - meal_time).dt.total_seconds().to_numpy() / 60.0
        food_effect = g_food(elapsed, meal.CarbSize, parameters)

        bolus_effect = np.zeros_like(elapsed)
        bolus_start = meal_time - pd.Timedelta(
            minutes=parameters.insulin_duration_minutes + parameters.bolus_delay_minutes
        )
        nearby_boluses = boluses[boluses["EventDateTime"].between(bolus_start, window_end, inclusive="both")]
        for bolus in nearby_boluses.itertuples(index=False):
            bolus_elapsed = (trajectory["EventDateTime"] - bolus.EventDateTime).dt.total_seconds().to_numpy() / 60.0
            bolus_effect += g_insulin_bolus(
                bolus_elapsed, bolus.TotalBolusInsulinDelivered, parameters
            ) - g_insulin_bolus(
                (meal_time - bolus.EventDateTime).total_seconds() / 60.0,
                bolus.TotalBolusInsulinDelivered, parameters,
            )

        basal_effect = np.zeros_like(elapsed)
        if not basal.empty:
            # Only basal entries whose five-hour action can overlap the plotted
            # window matter.  This keeps full-subject batch plotting linear in
            # the local window rather than in the entire recording.
            basal_start = meal_time - pd.Timedelta(
                minutes=parameters.insulin_duration_minutes + parameters.bolus_delay_minutes
            )
            nearby_basal = basal[basal["EventDateTime"].between(basal_start, window_end, inclusive="both")]
            for basal_event in nearby_basal.itertuples(index=False):
                basal_elapsed = (trajectory["EventDateTime"] - basal_event.EventDateTime).dt.total_seconds().to_numpy() / 60.0
                # Centre the basal contribution at meal time so it does not
                # shift the known, observed glucose at elapsed time zero.
                basal_effect += g_insulin_basal(
                    basal_elapsed, basal_event.Basal, reference_basal, parameters=parameters
                ) - g_insulin_basal(
                    (meal_time - basal_event.EventDateTime).total_seconds() / 60.0,
                    basal_event.Basal, reference_basal, parameters=parameters,
                )

        insulin_effect = bolus_effect + basal_effect
        trajectory["meal_time"] = meal_time
        trajectory["baseline_glucose"] = baseline
        trajectory["g_food"] = food_effect
        trajectory["g_insulin"] = insulin_effect
        trajectory["prediction"] = baseline + food_effect + insulin_effect
        rows.append(trajectory)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def post_meal_prediction_metrics(predictions: pd.DataFrame, day: pd.DataFrame) -> dict[str, float | int]:
    """Return pointwise post-meal MAE/RMSE against recorded CGM values.

    Overlapping meal windows intentionally contribute separate errors: each is
    an assessment of the locally anchored event prediction.  The exact meal
    timestamp is omitted because anchoring it to the observed CGM makes that
    point zero-error by construction.
    """
    if predictions.empty:
        return {"n": 0, "mae": np.nan, "rmse": np.nan}
    observed = day[["EventDateTime", "CGM"]].copy()
    observed["CGM"] = pd.to_numeric(observed["CGM"], errors="coerce")
    comparison = predictions.merge(observed, on="EventDateTime", how="inner")
    comparison = comparison[comparison["EventDateTime"].ne(comparison["meal_time"])].dropna(
        subset=["prediction", "CGM"]
    )
    if comparison.empty:
        return {"n": 0, "mae": np.nan, "rmse": np.nan}
    error = comparison["prediction"] - comparison["CGM"]
    return {
        "n": int(len(error)),
        "mae": float(error.abs().mean()),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
    }


# The response equations and IOB analysis are implemented in their own module.
# Re-exporting them here preserves the original public imports while ensuring
# daily figures use the standalone CBG analysis implementation.
try:
    from .cbg_model_analysis import (  # type: ignore[no-redef]
        GlucoseResponseParameters,
        add_iob_column,
        g_food,
        g_insulin,
        g_insulin_basal,
        g_insulin_bolus,
        iob_fraction,
        post_meal_model_predictions,
        post_meal_prediction_metrics,
    )
except ImportError:  # pragma: no cover - supports running from the AZTID folder.
    from cbg_model_analysis import (  # type: ignore[no-redef]
        GlucoseResponseParameters,
        add_iob_column,
        g_food,
        g_insulin,
        g_insulin_basal,
        g_insulin_bolus,
        iob_fraction,
        post_meal_model_predictions,
        post_meal_prediction_metrics,
    )


# The source figures use generously sized labels so that they remain readable
# at their native 300 dpi resolution.
plt.rcParams.update(
    {
        "font.size": 14,
        "axes.titlesize": 16,
        "axes.labelsize": 14,
        "legend.fontsize": 14,
        "legend.title_fontsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 14,
    }
)


def count_zones(values: pd.Series, threshold: float, is_hyper: bool) -> int:
    """Return the count of contiguous runs above or below a threshold."""
    in_zone = values.gt(threshold) if is_hyper else values.lt(threshold)
    return int((in_zone & ~in_zone.shift(fill_value=False)).sum())


def auc(values: pd.Series) -> float:
    """Area under the CGM curve in mg h/dL, using the dataset's 5-min cadence."""
    if len(values) < 2:
        return 0.0
    return float(np.trapezoid(values.to_numpy(), dx=SAMPLE_MINUTES) / 60)


def zone_auc(values: pd.Series, threshold: float, is_hyper: bool) -> float:
    """Area outside the target range (mg h/dL above/below its threshold)."""
    offset = values - threshold if is_hyper else threshold - values
    return auc(offset.clip(lower=0))


def daily_statistics(data: pd.DataFrame) -> pd.DataFrame:
    """Return daily mean, median, maximum, and minimum CGM readings."""
    records: list[dict[str, object]] = []
    for day, group in data.groupby("date", sort=True):
        glucose = group["CGM"]
        records.append(
            {
                "date": day,
                "mean": glucose.mean(),
                "median": glucose.median(),
                "max": glucose.max(),
                "min": glucose.min(),
            }
        )
    return pd.DataFrame(records)


def format_summary_axis(axis: plt.Axes, stats: pd.DataFrame) -> None:
    axis.set_xticks(stats["date"])
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    axis.tick_params(axis="x", rotation=65)
    axis.grid(True, alpha=0.22)


def save_summary_plots(stats: pd.DataFrame, output_dir: Path) -> Path:
    """Write the full daily-statistics summary figure to ``output_dir``."""
    figure, axis = plt.subplots(figsize=(15, 9), dpi=300)
    axis.plot(stats["date"], stats["mean"], "o--", color="#ff7f0e", label="Mean")
    axis.plot(stats["date"], stats["median"], "o--", color="#1f77b4", label="Median")
    axis.plot(stats["date"], stats["max"], "o--", color="#d62728", label="Max")
    axis.plot(stats["date"], stats["min"], "o--", color="#2ca02c", label="Min")
    axis.set_title("Daily Statistical Analysis Over Time")
    axis.set_ylabel("Readings (CGM / BGM) mg/dl")
    axis.legend(title="Metrics", loc="upper right")
    format_summary_axis(axis, stats)
    figure.tight_layout()
    output_path = output_dir / "Full_Statistical_Summary.png"
    figure.savefig(output_path)
    plt.close(figure)
    return output_path


def event_rows(day: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return non-null event rows when an optional event column is present."""
    if column not in day.columns:
        return day.iloc[0:0]
    return day[day[column].notna()].copy()


def device_mode_intervals(day: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    """Return contiguous recorded sleep and exercise intervals for one day.

    The dataset records ``DeviceMode`` at each CGM sample while that mode is
    active; an empty value denotes normal operation.  Each interval ends at
    the next sample with a different mode, or one usual sample period after
    its final recorded sample when it reaches the end of the day.
    """
    if "DeviceMode" not in day.columns:
        return []

    def normalise_mode(value: str) -> str | None:
        value = value.strip().lower()
        if "sleep" in value:
            return "Sleep mode"
        if "exercise" in value:
            return "Exercise mode"
        return None

    timestamps = day["EventDateTime"].reset_index(drop=True)
    modes = day["DeviceMode"].fillna("").astype(str).map(normalise_mode).reset_index(drop=True)
    deltas = timestamps.diff().dropna()
    deltas = deltas[deltas.gt(pd.Timedelta(0))]
    sample_period = deltas.median() if not deltas.empty else pd.Timedelta(minutes=SAMPLE_MINUTES)

    intervals: list[tuple[pd.Timestamp, pd.Timestamp, str]] = []
    active_mode: str | None = None
    start_index: int | None = None
    for index, mode in enumerate(modes):
        if mode == active_mode:
            continue
        if active_mode is not None and start_index is not None:
            end = timestamps.iloc[index]
            if end > timestamps.iloc[start_index]:
                intervals.append((timestamps.iloc[start_index], end, active_mode))
        active_mode = mode
        start_index = index if mode is not None else None

    if active_mode is not None and start_index is not None:
        intervals.append((timestamps.iloc[start_index], timestamps.iloc[-1] + sample_period, active_mode))
    return intervals


def draw_daily_plot(
    day: pd.DataFrame,
    output_dir: Path,
    model_parameters: GlucoseResponseParameters = GlucoseResponseParameters(),
    insulin_history: pd.DataFrame | None = None,
    include_model: bool = True,
    forecast_predictions: pd.DataFrame | None = None,
    forecast_label: str = "ML CBG forecast",
) -> Path:
    """Write one day's CGM/events plus an optional prediction overlay.

    ``model_parameters`` can be replaced with patient-fitted values.  The
    Set ``include_model=False`` for descriptive CGM-only plots.  Otherwise,
    dashed overlays are anchored to observed glucose at meals and show the
    predicted response over ``post_meal_window_minutes``.  Supplying the full
    subject record as ``insulin_history`` preserves cross-midnight IOB.

    Pass ``forecast_predictions`` with ``EventDateTime`` and ``prediction``
    columns to display a full-day external forecast (for example, an ML
    model) in the same standard daily-reading figure. It takes precedence
    over the illustrative post-meal response overlay.
    """
    date_label = day["date"].iat[0].strftime("%Y-%m-%d")
    timestamps = day["EventDateTime"]
    glucose = day["CGM"]
    figure, axis = plt.subplots(figsize=(18, 12), dpi=300)

    mode_colours = {"Sleep mode": "#9370db", "Exercise mode": "#ffd166"}
    modes_present: set[str] = set()
    for start, end, mode in device_mode_intervals(day):
        axis.axvspan(start, end, color=mode_colours[mode], alpha=0.18, zorder=0)
        modes_present.add(mode)

    # Normal fill is deliberately drawn first; high/low areas then overlay it,
    # matching the visual hierarchy of the supplied images.
    axis.fill_between(timestamps, 0, glucose, color="#87ceeb", alpha=0.35, label="Normal Zone")
    axis.fill_between(
        timestamps, HYPERGLYCEMIA, glucose, where=glucose.gt(HYPERGLYCEMIA),
        interpolate=True, color="#ff4d4d", alpha=0.7, label="Hyperglycemia Zone",
    )
    axis.fill_between(
        timestamps, glucose, HYPOGLYCEMIA, where=glucose.lt(HYPOGLYCEMIA),
        interpolate=True, color="#4d4dff", alpha=0.7, label="Hypoglycemia Zone",
    )
    axis.plot(timestamps, glucose, color="#76c7e8", linewidth=1.6)
    axis.axhline(HYPERGLYCEMIA, color="red", linestyle="--", linewidth=1.5)
    axis.axhline(HYPOGLYCEMIA, color="blue", linestyle="--", linewidth=1.5)

    external_forecast = pd.DataFrame()
    if forecast_predictions is not None:
        required = {"EventDateTime", "prediction"}
        missing = required.difference(forecast_predictions.columns)
        if missing:
            raise ValueError(
                "forecast_predictions is missing required column(s): "
                f"{', '.join(sorted(missing))}"
            )
        columns = ["EventDateTime", "prediction"]
        if "observed_cgm" in forecast_predictions:
            columns.append("observed_cgm")
        external_forecast = forecast_predictions[columns].copy()
        external_forecast["EventDateTime"] = pd.to_datetime(external_forecast["EventDateTime"])
        external_forecast["prediction"] = pd.to_numeric(external_forecast["prediction"], errors="coerce")
        external_forecast = external_forecast.dropna().sort_values("EventDateTime")
        if not external_forecast.empty:
            axis.plot(
                external_forecast["EventDateTime"], external_forecast["prediction"],
                color="#6a3d9a", linestyle="--", linewidth=2.0, alpha=0.9, zorder=7,
            )

    model_predictions = (
        post_meal_model_predictions(day, model_parameters, insulin_history)
        if include_model and forecast_predictions is None else pd.DataFrame()
    )
    if not model_predictions.empty:
        for _, trajectory in model_predictions.groupby("meal_time", sort=False):
            axis.plot(
                trajectory["EventDateTime"], trajectory["prediction"],
                color="#6a3d9a", linestyle="--", linewidth=2.0, alpha=0.9, zorder=7,
            )

    insulin = event_rows(day, "TotalBolusInsulinDelivered")
    for row in insulin.itertuples():
        value = float(row.TotalBolusInsulinDelivered)
        axis.vlines(row.EventDateTime, 0, row.CGM, color="#17bebb", linewidth=0.8)
        axis.scatter(row.EventDateTime, row.CGM, color="#2bbec1", edgecolor="black", linewidth=0.5, s=24, zorder=5)
        axis.annotate(
            f"{value:g} unit", (row.EventDateTime, row.CGM), xytext=(0, 8),
            textcoords="offset points", ha="center", fontsize=12,
        )

    food = event_rows(day, "FoodDelivered")
    food = food[food["FoodDelivered"].gt(0)]
    for row in food.itertuples():
        carbs = getattr(row, "CarbSize", np.nan)
        axis.vlines(row.EventDateTime, 0, row.CGM, color="#ffd700", linewidth=0.8)
        axis.scatter(row.EventDateTime, row.CGM, color="#ffd700", edgecolor="black", linewidth=0.5, s=44, zorder=6)
        if pd.notna(carbs):
            axis.annotate(
                f"{float(carbs):.1f} gram", (row.EventDateTime, row.CGM), xytext=(0, -11),
                textcoords="offset points", ha="center", fontsize=12,
            )

    axis.set_title(f"Readings (CGM / BGM) on {date_label}")
    axis.set_xlabel("Time of Day")
    axis.set_ylabel("Readings (CGM / BGM) mg/dl")
    axis.set_ylim(bottom=0)
    axis.grid(False)
    hours = pd.date_range(timestamps.iloc[0].floor("h"), timestamps.iloc[-1].floor("h"), freq="h")
    axis.set_xticks(hours)
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axis.tick_params(axis="x", rotation=45)

    handles = [
        Line2D([], [], marker="o", color="#17bebb", markerfacecolor="#2bbec1", markeredgecolor="black", linewidth=0, label="Insulin Delivered"),
        Line2D([], [], marker="o", color="#ffd700", markerfacecolor="#ffd700", markeredgecolor="black", linewidth=0, label="Food Intake"),
        Patch(facecolor="#87ceeb", edgecolor="#76c7e8", alpha=0.35, label="Normal Zone"),
        Patch(facecolor="#ff4d4d", edgecolor="#ff4d4d", alpha=0.7, label="Hyperglycemia Zone"),
        Patch(facecolor="#4d4dff", edgecolor="#4d4dff", alpha=0.7, label="Hypoglycemia Zone"),
        Line2D([], [], color="red", linestyle="--", label="Hyperglycemia Threshold"),
        Line2D([], [], color="blue", linestyle="--", label="Hypoglycemia Threshold"),
    ]
    if not external_forecast.empty:
        handles.insert(2, Line2D([], [], color="#6a3d9a", linestyle="--", linewidth=2, label=forecast_label))
    elif include_model:
        handles.insert(2, Line2D([], [], color="#6a3d9a", linestyle="--", linewidth=2, label="Post-meal model prediction"))
    for mode in ("Sleep mode", "Exercise mode"):
        if mode in modes_present:
            handles.append(Patch(facecolor=mode_colours[mode], alpha=0.18, label=mode))
    axis.legend(handles=handles, loc="lower right", ncol=2)

    glucose_values = day["CGM"]
    if not external_forecast.empty:
        if "observed_cgm" in external_forecast:
            comparison = external_forecast.dropna(subset=["prediction", "observed_cgm"]).copy()
            comparison["CGM"] = pd.to_numeric(comparison["observed_cgm"], errors="coerce")
        else:
            observed = day[["EventDateTime", "CGM"]].copy()
            observed["CGM"] = pd.to_numeric(observed["CGM"], errors="coerce")
            comparison = external_forecast.merge(observed, on="EventDateTime", how="inner")
        comparison = comparison.dropna(subset=["prediction", "CGM"])
        if comparison.empty:
            model_metrics = {"n": 0, "mae": np.nan, "rmse": np.nan}
        else:
            error = comparison["prediction"] - comparison["CGM"]
            model_metrics = {
                "n": int(len(error)),
                "mae": float(error.abs().mean()),
                "rmse": float(np.sqrt(np.mean(np.square(error)))),
            }
    else:
        model_metrics = post_meal_prediction_metrics(model_predictions, day)
    total_auc = auc(glucose_values)
    hyper_auc = zone_auc(glucose_values, HYPERGLYCEMIA, is_hyper=True)
    hypo_auc = zone_auc(glucose_values, HYPOGLYCEMIA, is_hyper=False)
    hyper_count = count_zones(glucose_values, HYPERGLYCEMIA, is_hyper=True)
    hypo_count = count_zones(glucose_values, HYPOGLYCEMIA, is_hyper=False)
    hyper_minutes = int(glucose_values.gt(HYPERGLYCEMIA).sum() * SAMPLE_MINUTES)
    hypo_minutes = int(glucose_values.lt(HYPOGLYCEMIA).sum() * SAMPLE_MINUTES)
    box = dict(boxstyle="round", facecolor="white", edgecolor="gray", alpha=0.9)
    figure.text(
        0.055, 0.035,
        f"Total AUC of today (mg/h/dl): {total_auc:.2f}\n"
        f"AUC of Hyperglycemia Zone: {hyper_auc:.2f}\n"
        f"AUC of Hypoglycemia Zone: {hypo_auc:.2f}",
        fontsize=14, bbox=box,
    )
    model_text = ""
    if model_metrics["n"]:
        metric_label = forecast_label if not external_forecast.empty else "Post-meal"
        model_text = (
            f"\n{metric_label} MAE: {model_metrics['mae']:.1f} mg/dl"
            f"\n{metric_label} RMSE: {model_metrics['rmse']:.1f} mg/dl"
        )
    figure.text(
        0.47, 0.035,
        f"Mean: {glucose_values.mean():.2f}\n"
        f"Median: {glucose_values.median():.1f}\n"
        f"Max: {glucose_values.max():g}\n"
        f"Min: {glucose_values.min():g}{model_text}",
        fontsize=14, bbox=box,
    )
    figure.text(
        0.75, 0.035,
        f"Number of Hyperglycemia Zones: {hyper_count}\n"
        f"Number of Hypoglycemia Zones: {hypo_count}\n"
        f"Minutes in Hyperglycemia Zone: {hyper_minutes}\n"
        f"Minutes in Hypoglycemia Zone: {hypo_minutes}",
        fontsize=14, bbox=box,
    )
    figure.subplots_adjust(left=0.06, right=0.97, top=0.955, bottom=0.22)
    output_path = output_dir / f"Readings_{date_label}.png"
    figure.savefig(output_path)
    plt.close(figure)
    return output_path
