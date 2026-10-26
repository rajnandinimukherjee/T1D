"""Figures built from the shipped fit, ``Optimized CBG Model Parameters/``.

Run after the 25-subject fit has been written:

    python3 doc/scripts/make_results_figure.py

Reads ``fit_summary.json`` from the parameter store and writes
``fig_results.pdf``.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_figures import AQUA, BLUE, GRAY, INK, ORANGE, save, tidy  # noqa: E402

# The tracked parameter store is authoritative. An older store is rejected
# with a clear message rather than read: schema 1 silently lacks the gain
# fields, and reading one produced a confusing KeyError before this check
# existed.
STORE = ROOT / "Optimized CBG Model Parameters" / "fit_summary.json"
sys.path.insert(0, str(ROOT))

from cbg_parameter_fitting import FIT_SCHEMA_VERSION  # noqa: E402

# Imported rather than restated, so the check cannot drift from the writer.
REQUIRED_SCHEMA = FIT_SCHEMA_VERSION


def load_summary() -> dict:
    if not STORE.is_file():
        raise SystemExit(f"no parameter store at {STORE}")
    summary = json.loads(STORE.read_text())
    version = summary.get("schema_version")
    if version != REQUIRED_SCHEMA:
        raise SystemExit(
            f"{STORE} is schema_version {version}, but this script needs "
            f"{REQUIRED_SCHEMA}. Re-run fit_cbg_model_parameters.py to "
            f"regenerate the store."
        )
    print(f"  reading {STORE}")
    return summary


def figure_results() -> None:
    summary = load_summary()
    subjects = summary["subjects"]

    # Skill panels cover all 25 subjects, so they match the quoted cohort
    # figures; only the gains panel drops the subject whose carbohydrate
    # sensitivity is undetermined.
    # The gains panel drops only subjects whose carbohydrate sensitivity is
    # undetermined.  "partially_identified" is broader than that -- it fires
    # for any caveat, including a merely pinned nuisance gain -- so using the
    # status here would wrongly discard subjects whose kappa and sigma are
    # sound.
    def gains_usable(record: dict) -> bool:
        value = record.get("carb_sensitivity")
        if value is None:
            return False
        bounds = (record.get("identifiability") or {}).get("parameters_at_bounds") or []
        return "carb_sensitivity" not in bounds

    fitted = [s for s in subjects if gains_usable(s)]
    excluded = [s for s in subjects if not gains_usable(s)]
    excluded_ids = {s["patient"] for s in excluded}

    carb = np.array([s["carb_sensitivity"] for s in fitted])
    insulin = np.array([s["insulin_sensitivity"] for s in fitted])
    held_patients = np.array([s["patient"] for s in subjects])
    in_sample = np.array([s["metrics_after"]["skill_vs_flat"] for s in subjects]) * 100
    held_out = np.array([s["holdout_test"]["skill_vs_flat"] for s in subjects]) * 100

    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.5), gridspec_kw={"wspace": 0.36})

    # (a) held-out skill per subject, ordered
    ax = tidy(axes[0])
    order = np.argsort(held_out)
    positions = np.arange(len(order))
    colours = [
        GRAY if held_patients[i] in excluded_ids
        else (AQUA if held_out[i] > 0 else ORANGE)
        for i in order
    ]
    ax.bar(positions, held_out[order], color=colours, width=0.72)
    ax.axhline(0, color=GRAY, lw=0.8)
    median = float(np.median(held_out))
    ax.axhline(median, color=INK, lw=0.9, ls="--")
    ax.annotate(
        f"median {median:.1f}%", (len(order) - 0.4, median), xytext=(0, 4),
        textcoords="offset points", ha="right", fontsize=7.2, color=INK,
    )
    for slot, index in enumerate(order):
        if held_out[index] <= 0:
            ax.annotate(
                f"{held_patients[index]}", (slot, held_out[index]),
                xytext=(0, -3), textcoords="offset points", ha="center",
                va="top", fontsize=6.4, color=ORANGE,
            )
    ax.set_xticks([])
    ax.set_ylim(held_out.min() - 3.5, held_out.max() * 1.1)
    ax.set_xlabel("subjects, ordered by held-out skill")
    ax.set_ylabel("held-out skill (%)")
    ax.set_title("(a) Against the flat baseline", loc="left", pad=14)

    # (b) in-sample vs held-out: does it generalise?
    ax = tidy(axes[1])
    limits = (
        min(in_sample.min(), held_out.min()) - 3,
        max(in_sample.max(), held_out.max()) + 3,
    )
    ax.plot(limits, limits, color=GRAY, lw=0.8, ls="--")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.scatter(in_sample, held_out, s=18, color=BLUE, alpha=0.85, edgecolors="none")
    for patient, x, y in zip(held_patients, in_sample, held_out):
        if y <= 0:
            ax.annotate(
                f"{patient}", (x, y), xytext=(6, 0), textcoords="offset points",
                fontsize=6.6, color=ORANGE, va="center",
            )
    ax.set_xlim(*limits)
    ax.set_ylim(*limits)
    ax.set_xlabel("in-sample skill (%)")
    ax.set_ylabel("held-out skill (%)")
    ax.set_title("(b) Generalisation", loc="left", pad=14)

    # (c) the fitted gains, against the clinical rule
    ax = tidy(axes[2])
    ax.scatter(carb, insulin, s=18, color=BLUE, alpha=0.85, edgecolors="none")
    grid = np.linspace(0, carb.max() * 1.1, 20)
    # The rules of 500 and 1800 imply ISF/ICR = 3.6 mg/dL per gram, i.e. the
    # locus insulin_sens = carb_sens / 3.6 * ... -- plotted as kappa/sigma=1/ICR
    # is subject-specific, so the reference drawn is the 3.6 mg/dL/g level.
    ax.axvline(3.6, color=ORANGE, lw=1.0, ls=(0, (3, 2)))
    ax.annotate(
        "500/1800\nrule", (3.68, insulin.max() * 0.80), fontsize=6.6,
        color=ORANGE, ha="left", va="top",
    )
    ax.set_xlabel("carb sens. (mg/dL/g)")
    ax.set_ylabel("insulin sens. (mg/dL/U)")
    ax.set_title("(c) Fitted gains", loc="left", pad=14)

    ax.set_xlim(0, max(carb.max(), 3.6) * 1.32)
    save(fig, "fig_results.pdf")

    print(
        f"  gains fitted for {len(fitted)}/{len(subjects)} subjects; "
        f"held-out positive {int((held_out > 0).sum())}/{len(subjects)}; "
        f"median held-out {median:.1f}%"
    )


if __name__ == "__main__":
    print("Building results figure...")
    figure_results()
    print("Done.")
