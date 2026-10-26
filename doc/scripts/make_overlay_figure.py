"""Fitted versus default gains, on one day, on one pair of axes.

The pipeline's own daily renderer writes two separate full-day PNGs, which are
unreadable side by side at page width. This draws the same comparison as a
single focused panel so the difference is actually visible.

Only the *gains* differ between the two curves. Both use the same response
shapes, because those are hyperparameters now and the fit no longer moves
them: the comparison is between the clinical rules of 500 and 1800 and what
this subject's own record says, with the kernels held identical.

Run from the repository root:

    python3 doc/scripts/make_overlay_figure.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "doc" / "figures"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cbg_model_analysis import (  # noqa: E402
    GlucoseResponseParameters,
    WindowSelection,
    post_meal_model_predictions,
)
from cbg_parameter_fitting import FIT_SCHEMA_VERSION  # noqa: E402
from make_figures import AQUA, BLUE, GRAY, INK, ORANGE, save, tidy  # noqa: E402
from patient_data import load_patient_data  # noqa: E402

PATIENT = 6
DATE = "2023-12-09"


def fitted_parameters(patient: int) -> GlucoseResponseParameters:
    """Build the parameter object from the synced per-subject record.

    Read straight from the tracked store, rejecting a schema mismatch rather
    than reading a record whose gain fields may be absent.
    """
    path = ROOT / "Optimized CBG Model Parameters" / f"Subject {patient}.json"
    record = json.loads(path.read_text())
    if record.get("schema_version") != FIT_SCHEMA_VERSION:
        raise SystemExit(
            f"{path} is not a schema-{FIT_SCHEMA_VERSION} record; re-run "
            "fit_cbg_model_parameters.py"
        )
    values = record["parameters"]
    fields = GlucoseResponseParameters.__dataclass_fields__
    return GlucoseResponseParameters(
        **{k: v for k, v in values.items() if k in fields}
    )


def main() -> None:
    data = load_patient_data(ROOT, PATIENT)
    day = data[data["date"] == pd.Timestamp(DATE)].copy()
    if day.empty:
        raise SystemExit(f"no records for subject {PATIENT} on {DATE}")

    selection = WindowSelection(include_quiet_windows=False)
    default = GlucoseResponseParameters()
    fitted = fitted_parameters(PATIENT)

    predictions = {
        "default": post_meal_model_predictions(day, default, data, selection),
        "fitted": post_meal_model_predictions(day, fitted, data, selection),
    }

    fig, ax = plt.subplots(figsize=(6.8, 3.1))
    tidy(ax)
    ax.axhspan(70, 180, color=AQUA, alpha=0.07, zorder=0)
    ax.axhline(70, color=GRAY, lw=0.7, ls=":")
    ax.plot(
        day["EventDateTime"], day["CGM"], color=INK, lw=1.5,
        label="observed CGM", zorder=4,
    )

    styles = {
        "default": (
            ORANGE, (0, (4, 2)),
            f"rule-of-500/1800 gains ($\\kappa$={default.carb_sensitivity:.1f}, "
            f"$\\sigma$={default.insulin_sensitivity:.0f})",
        ),
        "fitted": (
            BLUE, "solid",
            f"fitted ($\\kappa$={fitted.carb_sensitivity:.2f}, "
            f"$\\sigma$={fitted.insulin_sensitivity:.1f})",
        ),
    }
    lowest = {}
    for key, frame in predictions.items():
        colour, style, label = styles[key]
        first = True
        for _, group in frame.groupby("anchor_time"):
            ax.plot(
                group["EventDateTime"], group["prediction"], color=colour,
                ls=style, lw=1.3, zorder=3,
                label=label if first else None,
            )
            first = False
        lowest[key] = float(frame["prediction"].min()) if not frame.empty else np.nan

    carbs = pd.to_numeric(day["CarbSize"], errors="coerce")
    meals = carbs.notna() & (carbs > 0)
    for time, grams in zip(day.loc[meals, "EventDateTime"], carbs[meals]):
        ax.axvline(time, color=GRAY, lw=0.7, zorder=1)
        ax.annotate(
            f"{grams:.0f} g", (time, ax.get_ylim()[1]), xytext=(2, -2),
            textcoords="offset points", fontsize=7.0, color=GRAY, va="top",
        )

    # Computed, not asserted: the claim about where the default gains land is
    # read off this run, so it cannot outlive the numbers that justified it.
    observed_low = float(day["CGM"].min())
    note = (
        f"rule-of-500/1800 gains predict a low of {lowest['default']:.0f} mg/dL "
        f"against the fit's {lowest['fitted']:.0f};\nthe day's observed low was "
        f"{observed_low:.0f} mg/dL"
    )
    if lowest["default"] < 70.0:
        note += ", below the 70 mg/dL threshold"
    ax.annotate(
        note,
        (0.015, 0.03), xycoords="axes fraction", fontsize=7.2, color=ORANGE,
        ha="left", va="bottom",
    )
    ax.set_ylabel("glucose (mg/dL)")
    ax.set_xlabel("time of day")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=3))
    ax.set_title(
        f"Subject {PATIENT}, {DATE}: the same kernels under two sets of gains",
        loc="left",
    )
    ax.legend(loc="upper left", fontsize=7.4, ncol=1)
    save(fig, "fig_overlay_comparison.pdf")

    print(f"  lowest prediction: default gains {lowest['default']:.1f} mg/dL, "
          f"fitted {lowest['fitted']:.1f} mg/dL, observed {observed_low:.1f} mg/dL")
    result = {
        "patient": PATIENT,
        "date": DATE,
        "lowest_default": lowest["default"],
        "lowest_fitted": lowest["fitted"],
        "lowest_observed": observed_low,
        "fitted_carb_sensitivity": fitted.carb_sensitivity,
        "fitted_insulin_sensitivity": fitted.insulin_sensitivity,
    }
    (FIGURES / "overlay_comparison.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    print("Building overlay comparison...")
    main()
    print("Done.")
