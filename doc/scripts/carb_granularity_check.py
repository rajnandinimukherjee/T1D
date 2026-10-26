"""Exploratory check: does gain attenuation track carbohydrate-count coarseness?

The fitted sensitivities run two to three times below the clinical rules of 500
and 1800.  Two mechanisms predict that, and this analysis cannot separate them
from the fit alone:

  (a) closed-loop damping -- the controller suppresses part of the excursion a
      dose would otherwise have caused, so the measured response is attenuated;
  (b) regression dilution -- carbohydrate counts are self-reported and noisy,
      and classical errors-in-variables biases a regression coefficient toward
      zero by roughly the ratio of true-signal variance to total regressor
      variance.

They differ in one testable way.  Regression dilution should bite hardest where
the carbohydrate counts are least reliable.  Coarse, round-numbered entries
(multiples of 5 or 10) are a proxy for guessed rather than weighed portions, so
if (b) dominates, subjects whose entries are mostly round should show lower
fitted carb sensitivity than subjects with varied, specific entries.

This is a weak test and it is reported as such: carb sensitivity varies between
people for many reasons, roundness is a crude proxy, and n = 24.  A null result
does not clear regression dilution, and a positive one would not establish it.

Run from the repository root:

    python3 doc/scripts/carb_granularity_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "doc" / "figures"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_figures import BLUE, GRAY, INK, ORANGE, save, tidy  # noqa: E402
from patient_data import load_patient_data  # noqa: E402


def carb_entries(patient: int) -> np.ndarray:
    data = load_patient_data(ROOT, patient)
    values = pd.to_numeric(data.get("CarbSize"), errors="coerce")
    return values[values.notna() & (values > 0)].to_numpy(dtype=float)


def roundness(values: np.ndarray) -> float:
    """Fraction of entries landing exactly on a multiple of 5 grams."""
    return float(np.mean(np.isclose(values % 5.0, 0.0) | np.isclose(values % 5.0, 5.0)))


def main() -> None:
    store = ROOT / "Optimized CBG Model Parameters" / "fit_summary.json"
    summary = json.loads(store.read_text())
    rows = []
    for subject in summary["subjects"]:
        # Select on whether *carb sensitivity* is usable, not on overall fit
        # status: "partially_identified" also fires for a pinned nuisance
        # gain, which says nothing about kappa.
        value = subject.get("carb_sensitivity")
        bounds = (subject.get("identifiability") or {}).get("parameters_at_bounds") or []
        if value is None or "carb_sensitivity" in bounds:
            continue
        values = carb_entries(subject["patient"])
        if values.size < 20:
            continue
        rows.append(
            {
                "patient": subject["patient"],
                "carb_sensitivity": subject["carb_sensitivity"],
                "roundness": roundness(values),
                "cv": float(np.std(values) / np.mean(values)),
                "n_entries": int(values.size),
            }
        )
    frame = pd.DataFrame(rows)

    rho, p_value = stats.spearmanr(frame["roundness"], frame["carb_sensitivity"])
    rho_cv, p_cv = stats.spearmanr(frame["cv"], frame["carb_sensitivity"])

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), gridspec_kw={"wspace": 0.3})

    ax = tidy(axes[0])
    ax.scatter(
        frame["roundness"] * 100, frame["carb_sensitivity"],
        s=20, color=BLUE, alpha=0.85, edgecolors="none",
    )
    ax.axhline(3.6, color=ORANGE, lw=1.0, ls=(0, (3, 2)))
    ax.annotate(
        "500/1800 rule", (ax.get_xlim()[0], 3.6), xytext=(2, 3),
        textcoords="offset points", fontsize=6.6, color=ORANGE,
    )
    ax.set_xlabel("carb entries on a multiple of 5 g (%)")
    ax.set_ylabel("carb sens. (mg/dL/g)")
    ax.set_title(
        f"(a) Coarseness: $\\rho={rho:.2f}$, $p={p_value:.2f}$", loc="left", pad=12
    )

    ax = tidy(axes[1])
    ax.scatter(
        frame["cv"], frame["carb_sensitivity"],
        s=20, color=BLUE, alpha=0.85, edgecolors="none",
    )
    ax.axhline(3.6, color=ORANGE, lw=1.0, ls=(0, (3, 2)))
    ax.set_xlabel("coefficient of variation of entries")
    ax.set_ylabel("carb sens. (mg/dL/g)")
    ax.set_title(
        f"(b) Spread: $\\rho={rho_cv:.2f}$, $p={p_cv:.2f}$", loc="left", pad=12
    )
    save(fig, "fig_carb_granularity.pdf")

    frame.to_csv(FIGURES / "carb_granularity.csv", index=False)
    result = {
        "n_subjects": int(len(frame)),
        "roundness_spearman_rho": float(rho),
        "roundness_spearman_p": float(p_value),
        "cv_spearman_rho": float(rho_cv),
        "cv_spearman_p": float(p_cv),
        "roundness_range": [float(frame["roundness"].min()), float(frame["roundness"].max())],
    }
    (FIGURES / "carb_granularity.json").write_text(json.dumps(result, indent=1))

    print(f"  n = {len(frame)} subjects")
    print(f"  roundness (% on multiples of 5): "
          f"{frame['roundness'].min() * 100:.0f}% to {frame['roundness'].max() * 100:.0f}%")
    print(f"  carb_sensitivity vs roundness : rho = {rho:+.2f}, p = {p_value:.3f}")
    print(f"  carb_sensitivity vs entry CV  : rho = {rho_cv:+.2f}, p = {p_cv:.3f}")
    print("  (regression dilution predicts a NEGATIVE rho in (a))")


if __name__ == "__main__":
    print("Carbohydrate granularity check...")
    main()
    print("Done.")
