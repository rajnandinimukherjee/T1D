"""Reusable loading utilities for AZT1D subject records.

The functions here are deliberately independent of any particular analysis or
visualisation.  They return a cleaned, chronologically ordered DataFrame while
preserving every column from the source CSV, so other analyses can use insulin,
food, or device fields without reimplementing file handling.

Example:
    from AZTID.patient_data import load_patient_data

    records = load_patient_data("AZTID", patient=6)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


TIMESTAMP_COLUMN = "EventDateTime"
GLUCOSE_COLUMN = "CGM"
DAY_COLUMN = "date"

# Basal rates above this are not insulin delivery.  The exports contain a
# clean break: ordinary rates top out near 6 U/h, then a cluster of values
# between 1300 and 1917 appears with nothing in between (subjects 1 and 16).
# Left in, a single such row becomes ~160 units of "extra" insulin in one
# five-minute interval and dominates any fit.
MAX_BASAL_UNITS_PER_HOUR = 15.0

# Basal is recorded sporadically -- 58-67% of rows, with runs of thousands of
# consecutive blanks.  A rate is carried forward only this far; beyond it the
# rate is treated as unknown rather than assumed to continue, so long blank
# stretches contribute no insulin instead of inventing it.
BASAL_FILL_LIMIT_MINUTES = 60.0

# Longest interval a single basal row may be credited with, so that a row
# followed by a sensor dropout is not charged with hours of delivery.
MAX_BASAL_INTERVAL_MINUTES = 30.0

BASAL_RATE_COLUMN = "basal_rate_units_per_hour"
BASAL_UNITS_COLUMN = "basal_units_delivered"
BASAL_REFERENCE_COLUMN = "basal_reference_units"
BOLUS_IS_AUTOMATIC_COLUMN = "bolus_is_automatic"

# Half-hour resolution for the time-of-day basal reference profile.
BASAL_PROFILE_BIN_MINUTES = 30
# Subject 14 uses the display label from the original export instead of the
# otherwise standard ``CGM`` heading.  Keep the input intact and expose a
# consistent analysis column for all subjects.
ALTERNATE_GLUCOSE_COLUMNS = ("Readings (CGM / BGM)",)


def _collapse_duplicate_timestamps(data: pd.DataFrame) -> pd.DataFrame:
    """Return one analysis record per timestamp without multiplying doses.

    Some source exports repeat a CGM timestamp many times.  Treating each
    repeat as a separate basal/bolus delivery distorts both the overlay and
    parameter fitting.  CGM and basal are represented by their median at that
    timestamp; event fields retain their largest recorded value so an event is
    not lost when it appears only on one of the repeated rows.
    """
    if not data[TIMESTAMP_COLUMN].duplicated().any():
        return data

    max_event_columns = {
        "CorrectionDelivered", "TotalBolusInsulinDelivered", "FoodDelivered", "CarbSize",
    }
    median_columns = {GLUCOSE_COLUMN, "Basal"}

    def first_present(values: pd.Series) -> object:
        present = values.dropna()
        return present.iloc[0] if not present.empty else np.nan

    aggregations: dict[str, object] = {}
    for column in data.columns:
        if column == TIMESTAMP_COLUMN:
            continue
        if column in median_columns:
            aggregations[column] = "median"
        elif column in max_event_columns:
            aggregations[column] = "max"
        else:
            aggregations[column] = first_present
    return data.groupby(TIMESTAMP_COLUMN, sort=False, as_index=False).agg(aggregations)


def _add_basal_columns(data: pd.DataFrame, basal_reference: str) -> pd.DataFrame:
    """Turn the sporadic ``Basal`` rate column into delivered insulin units.

    Three things happen here that the model depends on:

    1. Implausible rates are discarded rather than clipped -- the true value
       is unknown, so inventing a ceiling value would be worse than a blank.
    2. The remaining rates are carried forward as a step function, because a
       pump holds its rate between records, but only for a limited time.
    3. Units are derived from the *actual* interval to the next reading, not
       a hard-coded five minutes, so dropouts are costed correctly.

    ``basal_reference`` chooses what counts as this subject's usual delivery:
    ``"time-of-day"`` builds a half-hourly median profile, which removes the
    predictable diurnal part of a closed loop's behaviour; ``"median"`` uses
    one flat rate; ``"none"`` compares against zero.
    """
    if basal_reference not in {"time-of-day", "median", "none"}:
        raise ValueError(
            "basal_reference must be 'time-of-day', 'median', or 'none', "
            f"not {basal_reference!r}"
        )
    result = data.copy()
    if "Basal" not in result.columns:
        result[BASAL_RATE_COLUMN] = np.nan
        result[BASAL_UNITS_COLUMN] = 0.0
        result[BASAL_REFERENCE_COLUMN] = 0.0
        return result

    rate = pd.to_numeric(result["Basal"], errors="coerce")
    rate = rate.where(rate.ge(0) & rate.le(MAX_BASAL_UNITS_PER_HOUR))

    times = result[TIMESTAMP_COLUMN]
    # Forward-fill by elapsed time, not by row count, so the limit means the
    # same thing either side of a gap in the record.
    filled = rate.ffill()
    last_seen = times.where(rate.notna()).ffill()
    stale = (times - last_seen).dt.total_seconds() / 60.0 > BASAL_FILL_LIMIT_MINUTES
    filled = filled.where(~stale)

    interval = (
        times.shift(-1).sub(times).dt.total_seconds().div(60.0)
        .clip(lower=0.0, upper=MAX_BASAL_INTERVAL_MINUTES)
        .fillna(0.0)
    )
    result[BASAL_RATE_COLUMN] = filled
    result[BASAL_UNITS_COLUMN] = (filled * interval / 60.0).fillna(0.0)

    if basal_reference == "none":
        reference_rate = pd.Series(0.0, index=result.index)
    elif basal_reference == "median":
        reference_rate = pd.Series(float(filled.median(skipna=True) or 0.0), index=result.index)
    else:
        minutes_of_day = times.dt.hour * 60 + times.dt.minute
        bin_index = minutes_of_day // BASAL_PROFILE_BIN_MINUTES
        profile = filled.groupby(bin_index).transform("median")
        # Bins the subject has no data for fall back to their overall median.
        reference_rate = profile.fillna(filled.median(skipna=True)).fillna(0.0)

    # Only intervals with a known rate get a reference, so the deviation is
    # zero (not negative) wherever delivery is simply unrecorded.
    reference_rate = reference_rate.where(filled.notna(), 0.0)
    result[BASAL_REFERENCE_COLUMN] = (reference_rate * interval / 60.0).fillna(0.0)
    return result


def _add_bolus_source_column(data: pd.DataFrame) -> pd.DataFrame:
    """Flag boluses the AID algorithm issued on its own.

    ``BolusType`` carries exactly one automatic label in this dataset,
    ``"Automatic Bolus/Correction"``.  Those are the controller reacting to a
    high glucose reading, so they are caused by glucose as much as they cause
    it; the model keeps them in a separate term from user-initiated insulin
    to stop that feedback biasing the fitted insulin sensitivity.
    """
    result = data.copy()
    if "BolusType" not in result.columns:
        result[BOLUS_IS_AUTOMATIC_COLUMN] = False
        return result
    labels = result["BolusType"].astype("string").fillna("")
    result[BOLUS_IS_AUTOMATIC_COLUMN] = labels.str.contains(
        "automatic", case=False, regex=False
    ).fillna(False).to_numpy(dtype=bool)
    return result


def subject_csv_path(data_dir: Path | str, patient: int) -> Path:
    """Return the expected CSV path for a patient in the AZT1D layout."""
    if patient < 1:
        raise ValueError("patient must be a positive integer")
    base_dir = Path(data_dir)
    return base_dir / "CGM Records" / f"Subject {patient}" / f"Subject {patient}.csv"


def load_patient_data(
    data_dir: Path | str,
    patient: int,
    basal_reference: str = "time-of-day",
) -> pd.DataFrame:
    """Load and clean a patient's timestamped CGM records.

    ``EventDateTime`` is parsed as a datetime, ``CGM`` is converted to numeric,
    and rows without either value are excluded. Duplicate timestamps are
    collapsed to one analysis record. The result retains all source columns,
    is ordered by timestamp, and includes a normalized ``date`` column that is
    convenient for day-level analyses.

    Four derived columns are added for the response model:
    ``basal_rate_units_per_hour`` (cleaned, forward-filled rate),
    ``basal_units_delivered`` and ``basal_reference_units`` (insulin units in
    the interval starting at each row, actual and usual), and
    ``bolus_is_automatic``.  See :func:`_add_basal_columns` for what
    ``basal_reference`` selects.
    """
    source = subject_csv_path(data_dir, patient)
    if not source.is_file():
        raise FileNotFoundError(f"CGM file not found: {source}")

    data = pd.read_csv(source, parse_dates=[TIMESTAMP_COLUMN])
    glucose_source = GLUCOSE_COLUMN
    if glucose_source not in data.columns:
        glucose_source = next(
            (column for column in ALTERNATE_GLUCOSE_COLUMNS if column in data.columns),
            glucose_source,
        )
    required = {TIMESTAMP_COLUMN, glucose_source}
    missing = required.difference(data.columns)
    if missing:
        missing_columns = ", ".join(sorted(missing))
        raise ValueError(f"{source.name} is missing required column(s): {missing_columns}")

    if glucose_source != GLUCOSE_COLUMN:
        data[GLUCOSE_COLUMN] = data[glucose_source]
    data[GLUCOSE_COLUMN] = pd.to_numeric(data[GLUCOSE_COLUMN], errors="coerce")
    for column in {"Basal", "CorrectionDelivered", "TotalBolusInsulinDelivered", "FoodDelivered", "CarbSize"}:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    data = _collapse_duplicate_timestamps(data)
    data = data.dropna(subset=[TIMESTAMP_COLUMN, GLUCOSE_COLUMN]).sort_values(TIMESTAMP_COLUMN).copy()
    if data.empty:
        raise ValueError(f"No usable timestamped CGM readings in {source}")
    data[DAY_COLUMN] = data[TIMESTAMP_COLUMN].dt.normalize()
    data = data.reset_index(drop=True)
    # No row in this dataset carries insulin without a CGM reading, so the
    # dropna above cannot lose a dose; derive the insulin columns after it.
    data = _add_basal_columns(data, basal_reference)
    data = _add_bolus_source_column(data)
    return data


# A short alias for analyses that use the original script's terminology.
load_subject = load_patient_data
