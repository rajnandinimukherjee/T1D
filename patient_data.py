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


def subject_csv_path(data_dir: Path | str, patient: int) -> Path:
    """Return the expected CSV path for a patient in the AZT1D layout."""
    if patient < 1:
        raise ValueError("patient must be a positive integer")
    base_dir = Path(data_dir)
    return base_dir / "CGM Records" / f"Subject {patient}" / f"Subject {patient}.csv"


def load_patient_data(data_dir: Path | str, patient: int) -> pd.DataFrame:
    """Load and clean a patient's timestamped CGM records.

    ``EventDateTime`` is parsed as a datetime, ``CGM`` is converted to numeric,
    and rows without either value are excluded. Duplicate timestamps are
    collapsed to one analysis record. The result retains all source columns,
    is ordered by timestamp, and includes a normalized ``date`` column that is
    convenient for day-level analyses.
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
    return data


# A short alias for analyses that use the original script's terminology.
load_subject = load_patient_data
