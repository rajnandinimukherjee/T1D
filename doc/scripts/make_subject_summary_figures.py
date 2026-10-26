"""Worked summaries for three subjects: a good, a middling and a poor fit.

The cohort figures say how well the model does on average; they do not say
what a good or a bad subject actually looks like.  This script picks three
subjects by a stated rule, draws one summary row per subject, draws their
hour-of-day parameter profiles, and emits the per-hour parameter table.

Run from the repository root, after the fit and the pump-settings stage:

    python3 doc/scripts/make_subject_summary_figures.py

Writes ``fig_subject_examples.pdf``, ``fig_subject_hourly.pdf``,
``figures/hourly_parameter_table.tex`` and ``figures/subject_examples.json``.

Everything is recomputed here through ``prepare_fit_data`` and ``split_by_day``
rather than read from the store, and the in-sample metrics are checked against
the stored ``metrics_after``: the panels and the quoted numbers come from the
same path the fit used, and a drift between store and code fails loudly instead
of producing a plausible-looking figure.

One distinction the panels cannot quietly blur.  The held-out skill reported in
the store, and quoted in the document, comes from a *refit on the training days
alone* evaluated on the held-out days.  The shipped parameters, which are what
these panels draw, were fitted on every day.  The panels therefore show the
shipped model on the held-out days -- the days the reported skill was measured
on -- but they are not themselves the strict out-of-sample number, and they are
labelled that way rather than presented as if they were.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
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
    combine_columns,
    design_columns,
    flatten_windows,
)
from cbg_parameter_fitting import (  # noqa: E402
    PreparedFitData,
    evaluate_parameters,
    prepare_fit_data,
    split_by_day,
)
from make_figures import AQUA, BLUE, GRAY, GRID, INK, ORANGE, save, tidy  # noqa: E402
from patient_data import load_patient_data  # noqa: E402

STORE = ROOT / "Optimized CBG Model Parameters"
PUMP_STORE = ROOT / "Derived Pump Settings"
REQUIRED_SCHEMA = 2

# Absolute tolerance on the in-sample skill reproduced here against the value in
# the store.  The two go through the same code on the same windows, so anything
# above rounding means the store and the model have drifted apart.
SKILL_TOLERANCE = 5e-4

ROLE_LABEL = {
    "good": "best held-out skill",
    "median": "cohort median",
    "poor": "weakest derived",
}


@dataclass(frozen=True)
class Example:
    """One chosen subject, with everything the figures and the table need."""

    patient: int
    role: str  # "good", "median" or "poor"
    parameters: GlucoseResponseParameters
    summary: dict
    pump: dict
    test_prepared: PreparedFitData  # the held-out days only
    test_metrics: dict  # shipped parameters on those days
    reported_skill: float  # the store's held-out skill, from the training refit
    day: pd.Timestamp
    day_frame: pd.DataFrame


# ---------------------------------------------------------------------------
# Reading the two stores
# ---------------------------------------------------------------------------


def load_fit_summary() -> dict:
    path = STORE / "fit_summary.json"
    if not path.is_file():
        raise SystemExit(f"no parameter store at {path}")
    summary = json.loads(path.read_text())
    if summary.get("schema_version") != REQUIRED_SCHEMA:
        raise SystemExit(
            f"{path} is schema_version {summary.get('schema_version')}, but this "
            f"script needs {REQUIRED_SCHEMA}. Re-run fit_cbg_model_parameters.py."
        )
    return summary


def subject_parameters(patient: int) -> GlucoseResponseParameters:
    path = STORE / f"Subject {patient}.json"
    record = json.loads(path.read_text())
    if record.get("schema_version") != REQUIRED_SCHEMA:
        raise SystemExit(f"{path} is not a schema-{REQUIRED_SCHEMA} record")
    fields = GlucoseResponseParameters.__dataclass_fields__
    return GlucoseResponseParameters(
        **{k: v for k, v in record["parameters"].items() if k in fields}
    )


def pump_record(patient: int) -> dict:
    path = PUMP_STORE / f"Subject {patient}.json"
    if not path.is_file():
        raise SystemExit(
            f"no derived pump settings at {path}; run derive_pump_settings.py"
        )
    return json.loads(path.read_text())


def window_selection(summary: dict) -> WindowSelection:
    """The selection the shipped fit used, not this script's own defaults."""
    stored = summary["settings"]["window_selection"]
    fields = WindowSelection.__dataclass_fields__
    return WindowSelection(**{k: v for k, v in stored.items() if k in fields})


# ---------------------------------------------------------------------------
# Choosing the three subjects
# ---------------------------------------------------------------------------


def choose_subjects(summary: dict) -> list[tuple[str, dict]]:
    """Best, cohort-median and worst held-out skill, among derived subjects.

    Restricted to subjects the pump-settings stage actually derived a profile
    for, because a refused subject has no hour-of-day parameters to show.  The
    subjects with the worst skill in the cohort are all refusals, so the
    "poor" example here is the worst case that still reaches the pump stage --
    which is itself the point: the stage emits a full profile for it anyway.
    """
    statuses = {
        entry["patient"]: pump_record(entry["patient"]).get("status")
        for entry in summary["subjects"]
    }
    skill = {
        entry["patient"]: (entry.get("holdout_test") or {}).get("skill_vs_flat")
        for entry in summary["subjects"]
    }
    cohort_median = float(np.median([v for v in skill.values() if v is not None]))

    derived = [
        entry
        for entry in summary["subjects"]
        if statuses.get(entry["patient"]) == "derived"
        and skill[entry["patient"]] is not None
    ]
    derived.sort(key=lambda entry: skill[entry["patient"]], reverse=True)
    if len(derived) < 3:
        raise SystemExit("fewer than three subjects have derived pump settings")

    good, poor = derived[0], derived[-1]
    middle = min(
        (e for e in derived if e["patient"] not in {good["patient"], poor["patient"]}),
        key=lambda e: abs(skill[e["patient"]] - cohort_median),
    )
    print(
        f"  cohort median held-out skill {cohort_median * 100:.1f}%; "
        f"{len(derived)} of {len(summary['subjects'])} subjects derived"
    )
    return [("good", good), ("median", middle), ("poor", poor)]


# ---------------------------------------------------------------------------
# Rebuilding the held-out fit for one subject
# ---------------------------------------------------------------------------


def _rebuild(prepared: PreparedFitData, windows) -> PreparedFitData:
    """A PreparedFitData over a subset of windows, keeping the weighting rule."""
    equal_weight = not np.allclose(prepared.flat.weights, 1.0)
    return PreparedFitData(
        flat=flatten_windows(list(windows), equal_window_weight=equal_weight),
        selection=prepared.selection,
        observed_carb_ratio=prepared.observed_carb_ratio,
        total_daily_dose=prepared.total_daily_dose,
        median_carb_grams=prepared.median_carb_grams,
        n_days=len({w.day for w in windows}),
    )


def predicted_and_observed(
    prepared: PreparedFitData,
    parameters: GlucoseResponseParameters,
    use_reversion: bool,
) -> tuple[np.ndarray, np.ndarray]:
    columns = design_columns(prepared.flat, parameters.shape_vector, use_reversion)
    predicted = prepared.flat.baseline_glucose + combine_columns(
        columns, parameters.gain_vector
    )
    return predicted, prepared.flat.observed_glucose


def representative_day(
    prepared: PreparedFitData,
    parameters: GlucoseResponseParameters,
    use_reversion: bool,
) -> pd.Timestamp:
    """The held-out day whose own RMSE is closest to the subject's held-out RMSE.

    A typical day rather than the best one.  Picking the best-fitting day would
    make every subject look like a good subject, which is the opposite of what
    these panels are for.  Days carrying a meal anchor are preferred, because a
    day of corrections alone shows nothing about the carbohydrate term.
    """
    overall = evaluate_parameters(prepared, parameters, use_reversion)["rmse"]
    days = sorted({w.day for w in prepared.flat.windows})
    scored: list[tuple[int, float, pd.Timestamp]] = []
    for day in days:
        windows = [w for w in prepared.flat.windows if w.day == day]
        if len(windows) < 2:
            continue
        has_meal = any(w.anchor_kind == "meal" for w in windows)
        rmse = evaluate_parameters(
            _rebuild(prepared, windows), parameters, use_reversion
        )["rmse"]
        scored.append((0 if has_meal else 1, abs(rmse - overall), day))
    if not scored:
        return days[0]
    scored.sort(key=lambda item: (item[0], item[1]))
    return scored[0][2]


def build_example(role: str, entry: dict, summary: dict) -> Example:
    patient = entry["patient"]
    settings = summary["settings"]
    use_reversion = bool(settings.get("use_reversion", False))
    parameters = subject_parameters(patient)

    data = load_patient_data(ROOT, patient)
    prepared = prepare_fit_data(data, window_selection(summary))

    # The reproducibility check runs against ``metrics_after``, which is the
    # shipped parameters on every window -- exactly what is recomputed here.
    # It is deliberately not run against ``holdout_test``: that figure comes
    # from a refit on the training days, so it is a different quantity and
    # would fail a check it was never meant to pass.
    in_sample = evaluate_parameters(prepared, parameters, use_reversion)
    stored_in_sample = (entry.get("metrics_after") or {}).get("skill_vs_flat", np.nan)
    drift = abs(in_sample["skill_vs_flat"] - stored_in_sample)
    if not np.isfinite(drift) or drift > SKILL_TOLERANCE:
        raise SystemExit(
            f"subject {patient}: recomputed in-sample skill "
            f"{in_sample['skill_vs_flat']:.4f} does not match the stored "
            f"{stored_in_sample}. The store and the model code have drifted "
            f"apart; re-run fit_cbg_model_parameters.py."
        )

    _, test = split_by_day(prepared, int(settings.get("holdout_every", 4)))
    metrics = evaluate_parameters(test, parameters, use_reversion)
    day = representative_day(test, parameters, use_reversion)
    reported = (entry.get("holdout_test") or {}).get("skill_vs_flat")
    print(
        f"  subject {patient} ({role}): reported held-out skill "
        f"{reported * 100:.1f}%, shipped parameters on those days "
        f"{metrics['skill_vs_flat'] * 100:.1f}%, {test.n_windows} windows, "
        f"example day {day.date()}"
    )
    return Example(
        patient=patient,
        role=role,
        parameters=parameters,
        summary=entry,
        pump=pump_record(patient),
        test_prepared=test,
        test_metrics=metrics,
        reported_skill=float(reported),
        day=day,
        day_frame=data[data["date"] == day].copy(),
    )


# ---------------------------------------------------------------------------
# Figure 1: one summary row per subject
# ---------------------------------------------------------------------------


def figure_examples(examples: list[Example], use_reversion: bool) -> None:
    fig, axes = plt.subplots(
        len(examples), 3, figsize=(6.9, 6.6),
        gridspec_kw={
            "width_ratios": [2.0, 1.0, 1.0], "wspace": 0.42, "hspace": 0.62,
            "bottom": 0.10,
        },
    )

    for row, example in enumerate(examples):
        _panel_day(tidy(axes[row][0]), example, use_reversion)
        _panel_scatter(tidy(axes[row][1]), example, use_reversion)
        _panel_horizon(tidy(axes[row][2]), example, use_reversion)
        axes[row][0].set_title(
            f"Subject {example.patient} — {ROLE_LABEL[example.role]}, "
            f"reported held-out skill {example.reported_skill * 100:+.1f}%",
            loc="left", pad=8, fontsize=9.5,
        )

    # One legend for the whole figure.  Per-panel legends sat on top of the
    # traces at this size, and the three rows share every mark anyway.
    marks = [
        plt.Line2D([], [], color=INK, lw=1.3, label="observed CGM"),
        plt.Line2D([], [], color=BLUE, lw=1.3, label="model, one trajectory per window"),
        plt.Line2D([], [], color=ORANGE, lw=0, marker="o", ms=3.4, label="meal anchor"),
        plt.Line2D([], [], color=GRAY, lw=0, marker="o", ms=3.4, label="correction anchor"),
        plt.Line2D([], [], color=GRAY, lw=1.1, ls=(0, (4, 2)), label="flat baseline"),
    ]
    fig.legend(
        handles=marks, loc="lower center", ncol=5, fontsize=7.0,
        bbox_to_anchor=(0.5, -0.025), borderaxespad=0.0, columnspacing=1.4,
        handlelength=1.6,
    )
    save(fig, "fig_subject_examples.pdf")


def _panel_day(ax, example: Example, use_reversion: bool) -> None:
    day = example.day_frame
    ax.axhspan(70, 180, color=AQUA, alpha=0.07, zorder=0)
    ax.axhline(70, color=GRAY, lw=0.7, ls=":", zorder=1)
    ax.plot(
        day["EventDateTime"], day["CGM"], color=INK, lw=1.3,
        label="observed CGM", zorder=4,
    )

    windows = [w for w in example.test_prepared.flat.windows if w.day == example.day]
    for window in windows:
        predicted, _ = predicted_and_observed(
            _rebuild(example.test_prepared, [window]), example.parameters, use_reversion
        )
        times = window.anchor_time + pd.to_timedelta(window.elapsed_minutes, unit="m")
        ax.plot(times, predicted, color=BLUE, lw=1.2, zorder=3)
        ax.plot(
            [window.anchor_time], [window.baseline_glucose], marker="o", ms=3.0,
            color=ORANGE if window.anchor_kind == "meal" else GRAY, zorder=5,
        )

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=6))
    ax.set_ylabel("glucose (mg/dL)")
    ax.set_xlabel(f"{example.day.date()}, a held-out day")


def _panel_scatter(ax, example: Example, use_reversion: bool) -> None:
    predicted, observed = predicted_and_observed(
        example.test_prepared, example.parameters, use_reversion
    )
    limits = (
        float(min(predicted.min(), observed.min())) - 10,
        float(max(predicted.max(), observed.max())) + 10,
    )
    ax.plot(limits, limits, color=GRAY, lw=0.8, ls="--", zorder=3)
    ax.scatter(
        observed, predicted, s=2.0, color=BLUE, alpha=0.10,
        edgecolors="none", zorder=2, rasterized=True,
    )
    ax.set_xlim(*limits)
    ax.set_ylim(*limits)
    ax.set_aspect("equal", adjustable="box")
    ax.annotate(
        f"RMSE {example.test_metrics['rmse']:.0f}\n"
        f"flat {example.test_metrics['rmse_flat']:.0f}",
        (0.04, 0.96), xycoords="axes fraction", fontsize=7.0, color=INK,
        ha="left", va="top",
    )
    ax.set_xlabel("observed (mg/dL)")
    ax.set_ylabel("predicted (mg/dL)")


def _panel_horizon(ax, example: Example, use_reversion: bool) -> None:
    """RMSE against the flat baseline as a function of time since the anchor.

    The single skill number hides where the model earns it.  Both curves start
    near zero by construction -- every window is anchored on its own observed
    baseline -- so what matters is how they separate afterwards.
    """
    predicted, observed = predicted_and_observed(
        example.test_prepared, example.parameters, use_reversion
    )
    elapsed = example.test_prepared.flat.elapsed_minutes
    baseline = example.test_prepared.flat.baseline_glucose

    edges = np.arange(0.0, float(elapsed.max()) + 30.0, 30.0)
    centres, model_rmse, flat_rmse = [], [], []
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (elapsed >= low) & (elapsed < high)
        # A thin tail bin would swing the curve on a handful of points.
        if in_bin.sum() < 20:
            continue
        centres.append((low + high) / 2.0)
        model_rmse.append(
            float(np.sqrt(np.mean((predicted[in_bin] - observed[in_bin]) ** 2)))
        )
        flat_rmse.append(
            float(np.sqrt(np.mean((baseline[in_bin] - observed[in_bin]) ** 2)))
        )

    ax.plot(centres, flat_rmse, color=GRAY, lw=1.1, ls=(0, (4, 2)))
    ax.plot(centres, model_rmse, color=BLUE, lw=1.3)
    ax.set_xlabel("min since anchor")
    ax.set_ylabel("RMSE (mg/dL)")
    ax.set_ylim(bottom=0)


# ---------------------------------------------------------------------------
# Figure 2: hour-of-day parameter profiles
# ---------------------------------------------------------------------------

# Colour follows the document's role palette -- carbohydrate orange, insulin
# aqua, delivery gray -- rather than one colour per subject, so a panel is
# identifiable by what it plots and not by which row it sits in.
PROFILES = [
    ("carb_sensitivity_mg_dl_per_gram", r"$\kappa(h)$ (mg/dL/g)", ORANGE),
    ("insulin_sensitivity_mg_dl_per_unit", r"$\sigma(h)$ (mg/dL/U)", AQUA),
    ("basal_units_per_hour", r"basal$(h)$ (U/h)", GRAY),
]


def figure_hourly(examples: list[Example]) -> None:
    fig, axes = plt.subplots(
        len(examples), len(PROFILES), figsize=(6.9, 5.8),
        gridspec_kw={"wspace": 0.38, "hspace": 0.52},
    )

    for row, example in enumerate(examples):
        hourly = {record["hour"]: record for record in example.pump["hourly"]}
        hours = np.arange(24)
        circadian = example.pump.get("circadian_fit") or {}
        credible = all(
            bool(hourly[h].get("insulin_sensitivity_is_credible")) for h in hours
        )

        for column, (field, label, colour) in enumerate(PROFILES):
            ax = tidy(axes[row][column])
            values = np.array(
                [
                    np.nan if hourly[h].get(field) is None else float(hourly[h][field])
                    for h in hours
                ],
                dtype=float,
            )
            present = np.isfinite(values)
            # A sensitivity that failed its credibility gate is drawn dashed:
            # the number exists, but nothing downstream is allowed to use it.
            dashed = field == "insulin_sensitivity_mg_dl_per_unit" and not credible
            ax.plot(
                hours[present], values[present], color=colour, lw=1.4,
                ls=(0, (4, 2)) if dashed else "solid", marker="o", ms=2.2, zorder=3,
            )
            if present.any():
                ax.axhline(
                    float(np.nanmean(values)), color=INK, lw=0.7, ls=":", zorder=2
                )
            for hour in hours[~present]:
                ax.axvspan(hour - 0.5, hour + 0.5, color=GRID, alpha=0.7, zorder=0)
            ax.set_xlim(-0.6, 23.6)
            ax.set_xticks([0, 6, 12, 18])
            # Every panel starts at zero so the profiles are comparable across
            # subjects: an autoscaled axis turns a 5% ripple into a mountain.
            # The headroom leaves the annotations clear of the curve.
            top = float(np.nanmax(values)) if present.any() else 1.0
            ax.set_ylim(0, top * 1.45)
            ax.set_xlabel("hour of day")
            ax.set_ylabel(
                f"Subject {example.patient}\n{label}" if column == 0 else label
            )

        ratio = circadian.get("insulin_sensitivity_peak_to_trough_ratio")
        peak = circadian.get("insulin_sensitivity_peak_hour")
        if ratio is not None and peak is not None:
            axes[row][1].annotate(
                f"peak:trough {ratio:.2f}, peak {int(peak):02d}:00",
                (0.03, 0.04), xycoords="axes fraction", fontsize=6.8,
                color=GRAY, ha="left", va="bottom",
            )
        if not credible:
            axes[row][1].annotate(
                "fails the credibility gate:\ncorrection factor withheld",
                (0.03, 0.96), xycoords="axes fraction", fontsize=6.8,
                color=ORANGE, ha="left", va="top",
            )

    save(fig, "fig_subject_hourly.pdf")


# ---------------------------------------------------------------------------
# The per-hour parameter table
# ---------------------------------------------------------------------------


def fmt(value, places: int) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "--"
    return f"{value:.{places}f}"


def hourly_table(examples: list[Example]) -> None:
    rows: list[str] = []
    for hour in range(24):
        cells = [f"{hour:02d}"]
        for example in examples:
            record = next(r for r in example.pump["hourly"] if r["hour"] == hour)
            cells += [
                fmt(record.get("carb_sensitivity_mg_dl_per_gram"), 2),
                fmt(record.get("insulin_sensitivity_mg_dl_per_unit"), 1),
                fmt(record.get("icr_grams_per_unit"), 1),
                fmt(record.get("basal_units_per_hour"), 2),
            ]
        rows.append(" & ".join(cells) + r" \\")

    headings = " & ".join(
        rf"\multicolumn{{4}}{{c}}{{subject {e.patient} ({ROLE_LABEL[e.role]})}}"
        for e in examples
    )
    cmidrules = "".join(
        rf"\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(len(examples))
    )
    subheadings = " & ".join(
        [""]
        + [cell for _ in examples for cell in (r"$\kappa$", r"$\sigma$", "ICR", "basal")]
    )
    withheld = [
        e.patient
        for e in examples
        if not (e.pump.get("settings_emitted") or {}).get("correction_factor")
    ]
    withheld_note = (
        rf" No correction factor was emitted for subject {withheld[0]}: its "
        rf"$\sigma(h)$ fails the credibility gate of "
        rf"Section~\ref{{sec:pumpgates}}, so the reciprocal that would become "
        rf"the correction factor is withheld even though $\sigma(h)$ itself is "
        rf"tabulated here."
        if len(withheld) == 1
        else ""
    )

    table = rf"""% Generated by doc/scripts/make_subject_summary_figures.py -- do not edit by hand.
\begin{{table}}[htbp]
\centering
\scriptsize
\setlength{{\tabcolsep}}{{3.0pt}}
\caption{{The fitted parameters as a function of hour of day, for the three
worked subjects. $\kappa$ is carbohydrate sensitivity (mg/dL per g), $\sigma$
insulin sensitivity (mg/dL per U), ICR the implied carbohydrate ratio (g per U,
$=\sigma/\kappa$), and basal the hourly rate of Section~\ref{{sec:pump}} (U/h).
A dash in a basal column is an hour with fewer than twelve fasting samples,
emitted as null rather than interpolated.{withheld_note} Generated from
\code{{Derived Pump Settings/}} rather than transcribed.}}
\label{{tab:hourly}}
\begin{{tabular}}{{@{{}}r cccc cccc cccc@{{}}}}
\toprule
hour & {headings} \\
{cmidrules}
{subheadings} \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    destination = FIGURES / "hourly_parameter_table.tex"
    destination.write_text(table)
    print(f"  wrote {destination.relative_to(ROOT)}")


# ---------------------------------------------------------------------------


def write_numbers(examples: list[Example], summary: dict) -> None:
    """Every number the prose quotes, so the text cannot drift from the fit."""
    skills = [
        (entry.get("holdout_test") or {}).get("skill_vs_flat")
        for entry in summary["subjects"]
    ]
    payload = {
        "cohort_median_holdout_skill": float(
            np.median([s for s in skills if s is not None])
        ),
        "subjects": [],
    }
    for example in examples:
        circadian = example.pump.get("circadian_fit") or {}
        hourly = example.pump["hourly"]

        def spread(field: str) -> list[float] | None:
            values = [r[field] for r in hourly if r.get(field) is not None]
            return [min(values), max(values)] if values else None

        payload["subjects"].append(
            {
                "patient": example.patient,
                "role": example.role,
                "example_day": str(example.day.date()),
                "reported_holdout_skill": example.reported_skill,
                "shipped_on_holdout_days": example.test_metrics,
                "fit_status": example.summary.get("fit_status"),
                "pump_status": example.pump.get("status"),
                "correction_factor_emitted": bool(
                    (example.pump.get("settings_emitted") or {}).get("correction_factor")
                ),
                "shrinkage_accepted": circadian.get("shrinkage_accepted"),
                "collapsed_to_flat_profile": circadian.get("collapsed_to_flat_profile"),
                "insulin_peak_to_trough": circadian.get(
                    "insulin_sensitivity_peak_to_trough_ratio"
                ),
                "insulin_peak_hour": circadian.get("insulin_sensitivity_peak_hour"),
                "kappa_range": spread("carb_sensitivity_mg_dl_per_gram"),
                "sigma_range": spread("insulin_sensitivity_mg_dl_per_unit"),
                "icr_range": spread("icr_grams_per_unit"),
                "hours_with_basal_estimate": (example.pump.get("coverage") or {}).get(
                    "hours_with_basal_estimate"
                ),
            }
        )
    destination = FIGURES / "subject_examples.json"
    destination.write_text(json.dumps(payload, indent=1))
    print(f"  wrote {destination.relative_to(ROOT)}")


def main() -> None:
    summary = load_fit_summary()
    use_reversion = bool(summary["settings"].get("use_reversion", False))
    examples = [
        build_example(role, entry, summary) for role, entry in choose_subjects(summary)
    ]
    figure_examples(examples, use_reversion)
    figure_hourly(examples)
    hourly_table(examples)
    write_numbers(examples, summary)


if __name__ == "__main__":
    print("Building worked-subject summaries...")
    main()
    print("Done.")
