"""The derived hour-of-day carbohydrate ratio, per subject and across the cohort.

The pump-settings stage derives three hourly profiles -- basal rate, correction
factor and carbohydrate ratio -- and the document previously plotted none of
them.  The carbohydrate ratio is the one worth drawing, for the reason
Section~\\ref{sec:pump} gives: the prior acts only on the constant term of each
Fourier series, so the *level* of the ICR substantially restates the subject's
own pump setting while the *shape* is estimated from glucose.  Normalising each
subject to their own daily mean therefore strips out the part that is prior
dominated and plots only the part the data determined.

Two panels, both reading hour of day left to right:

  (a) every derived subject's profile, normalised to its own daily mean.  The
      lines are deliberately uncoloured: with 21 of them, identity is not
      recoverable from hue and the question the panel answers is about spread,
      not about which subject is which.
  (b) the cohort median of those normalised profiles with its interquartile
      band, against the flat reference at 1.0.

Run from the repository root, after derive_pump_settings.py:

    python3 doc/scripts/make_icr_figure.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "doc" / "figures"
SETTINGS = ROOT / "Derived Pump Settings"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_figures import BLUE, GRAY, INK, ORANGE, save, tidy  # noqa: E402

HOURS = np.arange(24)


def subject_profiles() -> tuple[list[int], np.ndarray]:
    """Hourly ICR for every subject the pump stage actually derived.

    A refused subject has no profile at all, and is absent rather than drawn
    flat: a missing row and a row with no diurnal structure mean different
    things and must not look alike.
    """
    patients: list[int] = []
    rows: list[np.ndarray] = []
    for path in sorted(SETTINGS.glob("Subject *.json")):
        record = json.loads(path.read_text())
        if record.get("status") != "derived":
            continue
        hourly = record.get("hourly") or []
        values = [hour.get("icr_grams_per_unit") for hour in hourly]
        if len(values) != 24 or any(v is None for v in values):
            continue
        patients.append(int(record["patient"]))
        rows.append(np.asarray(values, dtype=float))
    if not rows:
        raise SystemExit(
            f"no derived subject in {SETTINGS} carries a full 24-hour ICR "
            "profile; run derive_pump_settings.py first"
        )
    order = np.argsort(patients)
    return [patients[i] for i in order], np.stack([rows[i] for i in order])


def main() -> None:
    patients, absolute = subject_profiles()
    # Divide out each subject's own daily mean: the level is prior dominated,
    # the shape is not, and only the shape belongs on these axes.
    normalised = absolute / absolute.mean(axis=1, keepdims=True)

    median = np.median(normalised, axis=0)
    low = np.percentile(normalised, 25, axis=0)
    high = np.percentile(normalised, 75, axis=0)

    # A SHARED y-axis, deliberately.  The finding this figure supports is that
    # individual subjects carry real diurnal structure while the cohort median
    # is nearly flat, and that comparison only reads if both panels are drawn
    # against the same scale.  Giving (b) its own axis would magnify the median
    # into a shape it does not have.
    fig, axes = plt.subplots(
        1, 2, figsize=(6.9, 2.6), sharey=True, gridspec_kw={"wspace": 0.12}
    )

    # (a) the ensemble.  Uncoloured on purpose -- see the module docstring.
    ax = tidy(axes[0])
    ax.axhline(1.0, color=ORANGE, lw=1.0, ls=(0, (3, 2)), zorder=2)
    for row in normalised:
        ax.plot(HOURS, row, color=GRAY, lw=0.8, alpha=0.45, zorder=1)
    ax.set_xlabel("hour of day")
    ax.set_ylabel("ICR / subject's daily mean")
    ax.set_xticks([0, 6, 12, 18, 23])
    ax.set_title(f"(a) All {len(patients)} derived subjects", loc="left", pad=12)

    # (b) the cohort summary.  One series, so no legend box: the title names it.
    ax = tidy(axes[1])
    ax.axhline(1.0, color=ORANGE, lw=1.0, ls=(0, (3, 2)), zorder=2)
    ax.fill_between(
        HOURS, low, high, color=BLUE, alpha=0.18, lw=0, zorder=1,
        label="interquartile range",
    )
    ax.plot(HOURS, median, color=BLUE, lw=2.0, zorder=3, label="cohort median")
    ax.set_xlabel("hour of day")
    ax.set_xticks([0, 6, 12, 18, 23])
    ax.set_title("(b) Cohort median and spread", loc="left", pad=12)
    ax.legend(loc="lower left", fontsize=7.0, frameon=False)

    save(fig, "fig_icr_profile.pdf")

    peak_hour = int(HOURS[int(np.argmax(median))])
    trough_hour = int(HOURS[int(np.argmin(median))])
    spread = float(median.max() / median.min())
    per_subject_spread = normalised.max(axis=1) / normalised.min(axis=1)

    result = {
        "n_subjects": len(patients),
        "patients": patients,
        "median_profile": [round(float(v), 4) for v in median],
        "median_peak_hour": peak_hour,
        "median_trough_hour": trough_hour,
        "median_peak_to_trough": round(spread, 4),
        "per_subject_peak_to_trough_median": round(
            float(np.median(per_subject_spread)), 4
        ),
        "per_subject_peak_to_trough_max": round(float(per_subject_spread.max()), 4),
        "absolute_icr_g_per_unit_median": round(float(np.median(absolute)), 2),
        "absolute_icr_g_per_unit_range": [
            round(float(absolute.min()), 2), round(float(absolute.max()), 2)
        ],
    }
    (FIGURES / "icr_profile.json").write_text(json.dumps(result, indent=1) + "\n")

    print(f"  n = {len(patients)} derived subjects")
    print(f"  cohort median profile peaks at {peak_hour:02d}:00 and troughs at "
          f"{trough_hour:02d}:00, {spread:.2f} peak to trough")
    print(f"  per-subject peak-to-trough: median {np.median(per_subject_spread):.2f}, "
          f"max {per_subject_spread.max():.2f}")
    print(f"  absolute ICR {absolute.min():.1f}-{absolute.max():.1f} g/U "
          f"(median {np.median(absolute):.1f})")


if __name__ == "__main__":
    print("Building the ICR profile figure...")
    main()
    print("Done.")
