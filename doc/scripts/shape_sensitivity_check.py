"""How much do the answers depend on the two response-shape hyperparameters?

``food_peak_minutes`` and ``insulin_peak_minutes`` are set from the literature
rather than fitted, which moves a question out of the optimiser and onto the
reader: *are those the right values, and how much would it matter if they were
not?*  A hyperparameter that is never varied is just an unexamined assumption,
so this sweeps both over a grid and reports three things:

  (a) where held-out skill actually peaks, per subject and for the cohort,
      against where the literature puts the two shapes;
  (b) how far the interpretable gains -- carbohydrate and insulin sensitivity,
      the quantities the project exists to measure -- move across that grid;
  (c) how flat the surface is, because a flat surface is simultaneously the
      reason the shapes could not be fitted and the reason it does not much
      matter that they were not.

Gains are solved on training days and scored on held-out days at every grid
point, so a shape that wins here wins out of sample.  Everything else --
windows, weights, the carbohydrate-ratio prior -- is held at the defaults the
shipped fit uses.

Run from the repository root:

    python3 doc/scripts/shape_sensitivity_check.py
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cbg_model_analysis import GlucoseResponseParameters  # noqa: E402
from cbg_parameter_fitting import (  # noqa: E402
    InsufficientMealDataError,
    evaluate_parameters,
    prepare_fit_data,
    solve_gains,
    split_by_day,
)
from make_figures import BLUE, GRAY, INK, ORANGE, save, tidy  # noqa: E402
from patient_data import load_patient_data  # noqa: E402

CARB_PEAKS = np.arange(15.0, 101.0, 5.0)
INSULIN_PEAKS = np.arange(50.0, 201.0, 10.0)
ICR_PRIOR_STRENGTH = 8.0
HOLDOUT_EVERY = 4
REVERSION_TAU = GlucoseResponseParameters().reversion_tau_minutes

# Subject 23 records no carbohydrate at all, so its carbohydrate column is
# empty and a carbohydrate peak time means nothing for it.  Including it would
# average a flat row into every cohort statistic here.
EXCLUDED = (23,)


def subject_surfaces(patient: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Held-out skill and both gains over the grid, for one subject.

    Returns ``(skill, carb_gain, insulin_gain)``, each indexed
    ``[carb_peak, insulin_peak]``, or ``None`` when the record cannot be split
    into training and held-out days.
    """
    data = load_patient_data(ROOT, patient)
    try:
        prepared = prepare_fit_data(data)
        train, test = split_by_day(prepared, HOLDOUT_EVERY)
    except InsufficientMealDataError:
        return None

    template = GlucoseResponseParameters(
        post_meal_window_minutes=prepared.selection.post_meal_window_minutes
    )
    shape = (CARB_PEAKS.size, INSULIN_PEAKS.size)
    skill = np.full(shape, np.nan)
    carb = np.full(shape, np.nan)
    insulin = np.full(shape, np.nan)

    for i, carb_peak in enumerate(CARB_PEAKS):
        for j, insulin_peak in enumerate(INSULIN_PEAKS):
            vector = np.array([carb_peak, insulin_peak, REVERSION_TAU])
            gains = solve_gains(train, vector, ICR_PRIOR_STRENGTH, False)
            fitted = template.with_shape(vector).with_gains(gains)
            skill[i, j] = evaluate_parameters(test, fitted, False)["skill_vs_flat"]
            carb[i, j] = fitted.carb_sensitivity
            insulin[i, j] = fitted.insulin_sensitivity
    return skill, carb, insulin


def main() -> None:
    defaults = GlucoseResponseParameters()
    literature = (
        int(np.argmin(np.abs(CARB_PEAKS - defaults.food_peak_minutes))),
        int(np.argmin(np.abs(INSULIN_PEAKS - defaults.insulin_peak_minutes))),
    )

    skills: list[np.ndarray] = []
    carbs: list[np.ndarray] = []
    insulins: list[np.ndarray] = []
    best: list[dict[str, float]] = []
    for patient in range(1, 26):
        if patient in EXCLUDED:
            continue
        result = subject_surfaces(patient)
        if result is None:
            continue
        skill, carb, insulin = result
        skills.append(skill)
        carbs.append(carb)
        insulins.append(insulin)
        flat = int(np.nanargmax(skill))
        i, j = np.unravel_index(flat, skill.shape)
        best.append({
            "patient": patient,
            "best_carb_peak": float(CARB_PEAKS[i]),
            "best_insulin_peak": float(INSULIN_PEAKS[j]),
            "best_skill": float(skill[i, j]),
            "skill_at_literature": float(skill[literature]),
        })
        print(
            f"  Subject {patient:>2}: best held-out skill {skill[i, j]:+.1%} at "
            f"p_c={CARB_PEAKS[i]:.0f}, p_i={INSULIN_PEAKS[j]:.0f}; "
            f"literature point gives {skill[literature]:+.1%}"
        )

    # The cohort surface is the MEDIAN across subjects, not the mean: a couple
    # of subjects have skill surfaces an order of magnitude larger than the
    # rest, and a mean would simply draw those two.
    cohort = np.median(np.stack(skills), axis=0)
    carb_surface = np.median(np.stack(carbs), axis=0)
    insulin_surface = np.median(np.stack(insulins), axis=0)

    flat = int(np.argmax(cohort))
    ci, cj = np.unravel_index(flat, cohort.shape)
    cohort_best = (float(CARB_PEAKS[ci]), float(INSULIN_PEAKS[cj]))
    cost = float(cohort[ci, cj] - cohort[literature])

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))

    ax = tidy(axes[0])
    mesh = ax.pcolormesh(
        INSULIN_PEAKS, CARB_PEAKS, cohort * 100.0, cmap="Blues", shading="nearest"
    )
    ax.plot(
        INSULIN_PEAKS[literature[1]], CARB_PEAKS[literature[0]],
        marker="o", ms=6, mfc="none", mec=ORANGE, mew=1.6, zorder=4,
    )
    ax.plot(
        cohort_best[1], cohort_best[0],
        marker="x", ms=6, color=INK, mew=1.6, zorder=4,
    )
    ax.set_xlabel("insulin peak $p_i$ (min)")
    ax.set_ylabel("carb peak $p_c$ (min)")
    ax.set_title("(a) Median held-out skill (%)", loc="left", pad=12)
    fig.colorbar(mesh, ax=ax, pad=0.02, fraction=0.05)

    ax = tidy(axes[1])
    ax.plot(CARB_PEAKS, carb_surface[:, literature[1]], color=BLUE, lw=1.4)
    ax.axvline(defaults.food_peak_minutes, color=ORANGE, lw=1.0, ls=(0, (3, 2)))
    ax.axhline(3.6, color=GRAY, lw=0.8, ls=":")
    ax.annotate(
        "500/1800 rule", (CARB_PEAKS[0], 3.6), xytext=(2, 3),
        textcoords="offset points", fontsize=6.6, color=GRAY,
    )
    ax.set_xlabel("carb peak $p_c$ (min)")
    ax.set_ylabel("carb sens. (mg/dL/g)")
    ax.set_title("(b) Median $\\kappa$ vs $p_c$", loc="left", pad=12)

    ax = tidy(axes[2])
    ax.plot(INSULIN_PEAKS, insulin_surface[literature[0], :], color=BLUE, lw=1.4)
    ax.axvline(defaults.insulin_peak_minutes, color=ORANGE, lw=1.0, ls=(0, (3, 2)))
    ax.set_xlabel("insulin peak $p_i$ (min)")
    ax.set_ylabel("insulin sens. (mg/dL/U)")
    ax.set_title("(c) Median $\\sigma$ vs $p_i$", loc="left", pad=12)

    save(fig, "fig_shape_sensitivity.pdf")

    # How far the gains move over the plausible literature band, which is the
    # number that decides whether the hyperparameter choice is load-bearing.
    carb_band = (CARB_PEAKS >= 25.0) & (CARB_PEAKS <= 70.0)
    insulin_band = (INSULIN_PEAKS >= 90.0) & (INSULIN_PEAKS <= 145.0)
    carb_line = carb_surface[:, literature[1]]
    insulin_line = insulin_surface[literature[0], :]
    carb_spread = float(
        carb_line[carb_band].max() / carb_line[carb_band].min()
    )
    insulin_spread = float(
        insulin_line[insulin_band].max() / insulin_line[insulin_band].min()
    )

    best_carb = np.array([b["best_carb_peak"] for b in best])
    best_insulin = np.array([b["best_insulin_peak"] for b in best])
    gap = np.array([b["best_skill"] - b["skill_at_literature"] for b in best])

    result = {
        "n_subjects": len(best),
        "excluded": list(EXCLUDED),
        "carb_peaks": CARB_PEAKS.tolist(),
        "insulin_peaks": INSULIN_PEAKS.tolist(),
        "literature_point": [
            float(defaults.food_peak_minutes),
            float(defaults.insulin_peak_minutes),
        ],
        "cohort_best_point": list(cohort_best),
        "cohort_skill_at_literature": float(cohort[literature]),
        "cohort_skill_at_best": float(cohort[ci, cj]),
        "cohort_skill_cost_of_literature_point": cost,
        "per_subject_best_carb_peak_median": float(np.median(best_carb)),
        "per_subject_best_carb_peak_range": [float(best_carb.min()), float(best_carb.max())],
        "per_subject_best_insulin_peak_median": float(np.median(best_insulin)),
        "per_subject_best_insulin_peak_range": [
            float(best_insulin.min()), float(best_insulin.max())
        ],
        "per_subject_skill_gap_median": float(np.median(gap)),
        "per_subject_skill_gap_max": float(gap.max()),
        "carb_gain_spread_over_25_70_min": carb_spread,
        "insulin_gain_spread_over_90_145_min": insulin_spread,
        "per_subject": best,
    }
    (FIGURES / "shape_sensitivity.json").write_text(json.dumps(result, indent=1))

    print()
    print(f"  n = {len(best)} subjects (subject 23 excluded: no carbohydrate)")
    print(f"  literature point: p_c = {defaults.food_peak_minutes:.0f}, "
          f"p_i = {defaults.insulin_peak_minutes:.0f} min")
    print(f"  cohort-best point: p_c = {cohort_best[0]:.0f}, p_i = {cohort_best[1]:.0f} min")
    print(f"  median held-out skill: {cohort[literature]:+.1%} at the literature "
          f"point, {cohort[ci, cj]:+.1%} at the best point (cost {cost:+.1%})")
    print(f"  per-subject best p_c: median {np.median(best_carb):.0f}, "
          f"range {best_carb.min():.0f}-{best_carb.max():.0f} min")
    print(f"  per-subject best p_i: median {np.median(best_insulin):.0f}, "
          f"range {best_insulin.min():.0f}-{best_insulin.max():.0f} min")
    print(f"  per-subject skill forgone: median {np.median(gap):+.1%}, "
          f"worst {gap.max():+.1%}")
    print(f"  kappa varies {carb_spread:.2f}x over p_c = 25-70 min")
    print(f"  sigma varies {insulin_spread:.2f}x over p_i = 90-145 min")


if __name__ == "__main__":
    print("Response-shape sensitivity sweep...")
    main()
    print("Done.")
