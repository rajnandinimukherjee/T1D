"""Generate every figure used by ``doc/analysis_chain.tex``.

Run from the repository root:

    python3 doc/scripts/make_figures.py

Each figure is written to ``doc/figures/`` as a vector PDF.  Figures are built
from the real AZT1D records and from the live model code in
``cbg_model_analysis.py``, so a change to the model changes the figures.

Colour roles (validated categorical palette, see doc/analysis_chain.tex):
    observed CGM .............. ink      #0b0b0b
    model prediction .......... blue     #2a78d6
    carbohydrate term ......... orange   #eb6834
    insulin term .............. aqua     #1baf7a  (dashed = closed-loop)
    drift / nuisance .......... gray     #52514e
"""

from __future__ import annotations

import json
import sys
import warnings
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

from cbg_model_analysis import (  # noqa: E402
    CARB_RESPONSE_ORDER,
    INSULIN_RESPONSE_ORDER,
    GlucoseResponseParameters,
    WindowSelection,
    design_columns,
    design_matrix,
    extract_windows,
    predict_window,
    predict_window_components,
    response_fraction,
    response_rate,
)
from cbg_parameter_fitting import prepare_fit_data  # noqa: E402
from patient_data import load_patient_data  # noqa: E402

INK = "#0b0b0b"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
GRAY = "#52514e"
GRID = "#d9d8d4"

# One subject carries every figure.  Subject 15 is chosen because this day
# exercises all four streams (meals, user boluses, automatic boluses, a fully
# recorded basal rate) and because the subject has by far the most correction
# windows, which is what Figure 9 needs.
_DEFAULTS = GlucoseResponseParameters()
CARB_PEAK = _DEFAULTS.food_peak_minutes
INSULIN_PEAK = _DEFAULTS.insulin_peak_minutes

EXAMPLE_PATIENT = 15
EXAMPLE_DATE = "2024-02-13"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "axes.edgecolor": GRAY,
        "axes.linewidth": 0.6,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "lines.linewidth": 1.4,
    }
)


def tidy(ax: plt.Axes) -> plt.Axes:
    """Recessive axes: drop the top/right spines, keep the grid quiet."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


def save(fig: plt.Figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path.relative_to(ROOT)}")


def example_day(patient: int = EXAMPLE_PATIENT, date: str = EXAMPLE_DATE):
    """Return (full record, one day's slice) for the worked example."""
    data = load_patient_data(ROOT, patient)
    day = data[data["date"] == pd.Timestamp(date)].copy()
    if day.empty:
        raise SystemExit(f"no records for subject {patient} on {date}")
    return data, day


# ---------------------------------------------------------------------------
# Figure 1 -- what one day of the raw record looks like
# ---------------------------------------------------------------------------


def figure_raw_day() -> None:
    _, day = example_day()
    times = day["EventDateTime"]
    carbs = pd.to_numeric(day["CarbSize"], errors="coerce")
    bolus = pd.to_numeric(day["TotalBolusInsulinDelivered"], errors="coerce")
    is_auto = day["bolus_is_automatic"].to_numpy(dtype=bool)

    # Four stacked panels rather than twin y-axes: bolus units and basal rate
    # are different quantities on different scales, and overlaying them on one
    # axis would invite exactly the misreading the separation prevents.
    fig, axes = plt.subplots(
        4, 1, figsize=(6.6, 5.6), sharex=True,
        gridspec_kw={"height_ratios": [2.6, 0.95, 0.95, 0.95], "hspace": 0.16},
    )

    ax = tidy(axes[0])
    ax.axhspan(70, 180, color=AQUA, alpha=0.07, zorder=0)
    ax.plot(times, day["CGM"], color=INK, lw=1.3)
    ax.set_ylabel("CGM (mg/dL)")
    ax.annotate(
        "target range 70–180", (times.iloc[2], 180), xytext=(0, 3),
        textcoords="offset points", fontsize=7.2, color=GRAY,
    )
    ax.set_title(
        f"Subject {EXAMPLE_PATIENT}, {EXAMPLE_DATE}: one day of the record",
        loc="left",
    )

    ax = tidy(axes[1])
    meals = carbs.notna() & (carbs > 0)
    ax.vlines(times[meals], 0, carbs[meals], color=ORANGE, lw=2.4)
    # Entries can fall within minutes of each other, so stagger the labels
    # rather than letting them overprint.
    for order, (time, grams) in enumerate(zip(times[meals], carbs[meals])):
        ax.annotate(
            f"{grams:.0f} g", (time, grams), textcoords="offset points",
            xytext=(0, 3 + 9 * (order % 2)), ha="center", fontsize=7.2, color=ORANGE,
        )
    ax.set_ylabel("carbs (g)")
    ax.set_ylim(0, max(float(carbs[meals].max()) * 1.6, 10) if meals.any() else 10)

    ax = tidy(axes[2])
    user = bolus.notna() & (bolus > 0) & ~is_auto
    auto = bolus.notna() & (bolus > 0) & is_auto
    ax.vlines(times[user], 0, bolus[user], color=AQUA, lw=2.4)
    ax.vlines(times[auto], 0, bolus[auto], color=AQUA, lw=1.3, linestyle=(0, (2, 1.4)))
    ax.set_ylabel("bolus (U)")
    ax.set_ylim(0, max(float(bolus[user | auto].max()) * 1.5, 1))
    handles = [
        plt.Line2D([], [], color=AQUA, lw=2.4, label=f"user ({int(user.sum())})"),
        plt.Line2D(
            [], [], color=AQUA, lw=1.3, ls=(0, (2, 1.4)),
            label=f"automatic, AID ({int(auto.sum())})",
        ),
    ]
    ax.legend(handles=handles, loc="upper right", ncol=2, fontsize=7.2)

    ax = tidy(axes[3])
    ax.step(
        times, day["basal_rate_units_per_hour"], where="post", color=GRAY, lw=1.0,
    )
    ax.set_ylabel("basal (U/h)")
    ax.set_ylim(bottom=0)
    ax.set_xlabel("time of day")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=4))
    save(fig, "fig_raw_day.pdf")


# ---------------------------------------------------------------------------
# Figure 2 -- basal cleaning: the outlier break and the time-of-day reference
# ---------------------------------------------------------------------------


def figure_basal_cleaning() -> None:
    raw = pd.concat(
        [
            pd.read_csv(ROOT / "CGM Records" / f"Subject {p}" / f"Subject {p}.csv")
            .assign(subject=p)
            for p in (1, 16)
        ]
    )
    rate = pd.to_numeric(raw["Basal"], errors="coerce").dropna()

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), gridspec_kw={"wspace": 0.28})

    ax = tidy(axes[0])
    ax.hist(rate[rate <= 20], bins=60, color=BLUE, alpha=0.85)
    ax.set_yscale("log")
    ax.axvline(15.0, color=ORANGE, lw=1.2, ls="--")
    ax.annotate(
        "cut at 15 U/h", (15.0, ax.get_ylim()[1] * 0.3), xytext=(-6, 0),
        textcoords="offset points", ha="right", fontsize=7.5, color=ORANGE,
    )
    ax.set_xlabel("recorded basal rate (U/h)")
    ax.set_ylabel("rows (log)")
    ax.set_title("Plausible range, subjects 1 and 16", loc="left")

    ax = tidy(axes[1])
    extreme = rate[rate > 20]
    ax.hist(extreme, bins=40, color=ORANGE, alpha=0.9)
    ax.set_xlabel("recorded basal rate (U/h)")
    ax.set_ylabel("rows")
    ax.set_title(f"The corrupt cluster ({extreme.size} rows)", loc="left")
    ax.text(
        0.03, 0.9,
        f"nothing between\n{rate[rate <= 20].max():.1f} and {extreme.min():.0f} U/h",
        transform=ax.transAxes, fontsize=7.5, color=GRAY, va="top",
    )
    save(fig, "fig_basal_outliers.pdf")

    # --- the time-of-day reference profile -------------------------------
    data = load_patient_data(ROOT, EXAMPLE_PATIENT)
    minutes = data["EventDateTime"].dt.hour * 60 + data["EventDateTime"].dt.minute
    frame = pd.DataFrame(
        {
            "hour": minutes / 60.0,
            "rate": data["basal_rate_units_per_hour"],
            "delivered": data["basal_units_delivered"],
            "reference": data["basal_reference_units"],
        }
    )
    profile = frame.groupby((frame["hour"] * 2).astype(int) / 2.0)

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), gridspec_kw={"wspace": 0.28})

    ax = tidy(axes[0])
    median = profile["rate"].median()
    q1, q3 = profile["rate"].quantile(0.25), profile["rate"].quantile(0.75)
    ax.fill_between(median.index, q1, q3, color=BLUE, alpha=0.18, lw=0)
    ax.plot(median.index, median, color=BLUE)
    ax.set_xlabel("hour of day")
    ax.set_ylabel("basal rate (U/h)")
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 6))
    ax.set_title(f"Half-hourly reference profile, subject {EXAMPLE_PATIENT}", loc="left")
    ax.text(
        0.03, 0.92, "median (IQR shaded)", transform=ax.transAxes,
        fontsize=7.5, color=BLUE, va="top",
    )

    # Panel (b): the same idea on a single day, which is where the deviation
    # is actually formed.  A cross-day summary would hide the step structure.
    ax = tidy(axes[1])
    day = data[data["date"] == pd.Timestamp(EXAMPLE_DATE)]
    day_hours = day["EventDateTime"].dt.hour + day["EventDateTime"].dt.minute / 60.0
    day_rate = day["basal_rate_units_per_hour"].to_numpy(dtype=float)
    reference_rate = median.reindex((day_hours * 2).astype(int) / 2.0).to_numpy()
    ax.step(day_hours, day_rate, where="post", color=INK, lw=1.0)
    ax.step(day_hours, reference_rate, where="post", color=BLUE, lw=1.0, ls=(0, (3, 2)))
    ax.fill_between(
        day_hours, reference_rate, day_rate, where=day_rate >= reference_rate,
        step="post", color=ORANGE, alpha=0.35, lw=0,
    )
    ax.fill_between(
        day_hours, reference_rate, day_rate, where=day_rate < reference_rate,
        step="post", color=AQUA, alpha=0.35, lw=0,
    )
    ax.set_xlabel("hour of day")
    ax.set_ylabel("basal rate (U/h)")
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 6))
    ax.set_title(f"Deviation on {EXAMPLE_DATE}", loc="left")
    handles = [
        plt.Line2D([], [], color=INK, lw=1.0, label="delivered"),
        plt.Line2D([], [], color=BLUE, lw=1.0, ls=(0, (3, 2)), label="reference"),
    ]
    ax.set_ylim(0, float(np.nanmax(day_rate)) * 1.35)
    ax.legend(handles=handles, loc="upper left", fontsize=7.0, ncol=2)
    save(fig, "fig_basal_reference.pdf")


# ---------------------------------------------------------------------------
# Figure 3 -- the response kernels
# ---------------------------------------------------------------------------


def figure_kernels() -> None:
    elapsed = np.linspace(0, 420, 1200)
    carb_peak, insulin_peak = CARB_PEAK, INSULIN_PEAK

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"wspace": 0.26})

    ax = tidy(axes[0])
    # Hovorka's U_G, normalised to unit peak, drawn first as a wide underlay:
    # it is algebraically identical to the order-2 kernel, so the only way to
    # show the agreement is to let the thin line sit inside the thick one.
    hovorka = elapsed * np.exp(-elapsed / carb_peak) / carb_peak**2
    ax.plot(
        elapsed, hovorka / hovorka.max(), color=INK, lw=4.5, alpha=0.18,
        solid_capstyle="round",
    )
    carb_rate = response_rate(elapsed, carb_peak, CARB_RESPONSE_ORDER)
    insulin_rate = response_rate(elapsed, insulin_peak, INSULIN_RESPONSE_ORDER)
    ax.plot(elapsed, carb_rate, color=ORANGE)
    ax.plot(elapsed, insulin_rate, color=AQUA)
    ax.axvline(carb_peak, color=ORANGE, lw=0.7, ls=":")
    ax.axvline(insulin_peak, color=AQUA, lw=0.7, ls=":")
    ax.annotate(
        "carbohydrate, Erlang-2, $t_{\\max}=40$", (52, 1.11), color=ORANGE,
        fontsize=7.2, va="top",
    )
    ax.annotate(
        f"insulin, Erlang-3,\n$t_{{\\max}}={INSULIN_PEAK:.0f}$", (175, 0.80), color=AQUA,
        fontsize=7.2, va="top",
    )
    ax.annotate(
        "Hovorka $U_G$, normalised\n(coincides exactly)", xy=(165, 0.165),
        xytext=(232, 0.52), color=INK, fontsize=7.2, va="top", ha="left",
        arrowprops=dict(arrowstyle="->", color=INK, lw=0.6,
                        connectionstyle="arc3,rad=0.3"),
    )
    ax.set_xlabel("minutes since dose")
    ax.set_ylabel("response rate $a(\\tau)$")
    ax.set_title("Rate: how fast a dose is acting", loc="left")
    ax.set_ylim(0, 1.14)

    ax = tidy(axes[1])
    carb_acted = response_fraction(elapsed, carb_peak, CARB_RESPONSE_ORDER)
    insulin_acted = response_fraction(elapsed, insulin_peak, INSULIN_RESPONSE_ORDER)
    ax.plot(elapsed, carb_acted, color=ORANGE)
    ax.plot(elapsed, insulin_acted, color=AQUA)
    ax.axhline(1.0, color=GRAY, lw=0.7, ls="--")
    ax.annotate("carbohydrate $A_c$", (118, 0.70), color=ORANGE, fontsize=7.2)
    ax.annotate("insulin $A_i$", (205, 0.42), color=AQUA, fontsize=7.2)
    ax.annotate(
        "all of the dose has acted", (300, 1.02), color=GRAY, fontsize=7.2,
        ha="center",
    )
    ax.set_xlabel("minutes since dose")
    ax.set_ylabel("fraction acted $A(\\tau)$")
    ax.set_title("Cumulative: how much has acted", loc="left")
    ax.set_ylim(0, 1.14)
    save(fig, "fig_kernels.pdf")


# ---------------------------------------------------------------------------
# Figure 4 -- why cumulative kernels and not transient bumps
# ---------------------------------------------------------------------------


def figure_cumulative_vs_bump() -> None:
    # Run well past the 240-minute fitting window so that the asymptotic
    # behaviour of each formulation is visible rather than asserted.
    elapsed = np.linspace(0, 600, 1200)
    carbs, carb_sensitivity, insulin_sensitivity = 60.0, 3.6, 45.0
    baseline = 120.0
    correct, under, over = 4.8, 3.0, 6.6

    def cumulative(units: float) -> np.ndarray:
        return (
            baseline
            + carb_sensitivity * carbs * response_fraction(elapsed, 40.0, CARB_RESPONSE_ORDER)
            - insulin_sensitivity * units
            * response_fraction(elapsed, INSULIN_PEAK, INSULIN_RESPONSE_ORDER)
        )

    # The superseded formulation used transient kernels.  Comparing it at the
    # cumulative model's gains would be a straw man -- a transient model fitted
    # to the same data would simply have adopted different gains -- so its
    # gains are rescaled to reproduce the same peak excursion for the matched
    # case.  The structural point survives that rescaling, which is the point.
    peak_rise = float(cumulative(correct).max() - baseline)
    probe = (
        carb_sensitivity * carbs * response_rate(elapsed, 40.0, CARB_RESPONSE_ORDER)
        - insulin_sensitivity * correct
        * response_rate(elapsed, INSULIN_PEAK, INSULIN_RESPONSE_ORDER)
    )
    rescale = peak_rise / float(probe.max())

    def bump(units: float) -> np.ndarray:
        return baseline + rescale * (
            carb_sensitivity * carbs * response_rate(elapsed, 40.0, CARB_RESPONSE_ORDER)
            - insulin_sensitivity * units
            * response_rate(elapsed, INSULIN_PEAK, INSULIN_RESPONSE_ORDER)
        )

    cases = (
        (under, ORANGE, (0, (4, 2)), "under-bolused, 3.0 U"),
        (correct, INK, "solid", "matched, 4.8 U"),
        (over, AQUA, (0, (1, 1.6)), "over-bolused, 6.6 U"),
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8), gridspec_kw={"wspace": 0.08})

    for index, (model, title) in enumerate(
        ((bump, "(a) Superseded: transient kernels"),
         (cumulative, "(b) Adopted: cumulative kernels")),
    ):
        ax = tidy(axes[index])
        for units, colour, style, label in cases:
            curve = model(units)
            ax.plot(elapsed, curve, color=colour, ls=style, lw=1.3, label=label)
            ax.plot([600], [curve[-1]], "o", color=colour, ms=3.5)
        ax.axhline(baseline, color=GRAY, lw=0.8, ls=":")
        ax.axvspan(0, 240, color=BLUE, alpha=0.06, lw=0, zorder=0)
        ax.set_title(title, loc="left")
        ax.set_xlabel("minutes since meal")
        ax.set_xlim(0, 680)
        if index == 0:
            ax.set_ylabel("glucose (mg/dL)")
            ax.legend(loc="upper right", fontsize=7.2)
            ax.annotate(
                "fitting\nwindow", (120, 232), fontsize=7.0, color=BLUE, ha="center",
            )
        else:
            ax.tick_params(labelleft=False)
        spread = max(model(u)[-1] for u, *_ in cases) - min(
            model(u)[-1] for u, *_ in cases
        )
        ax.annotate(
            f"spread at 10 h:\n{spread:.0f} mg/dL", (615, 150), fontsize=7.2,
            color=INK, ha="center", va="top",
        )
    axes[0].sharey(axes[1])
    axes[0].set_ylim(40, 250)
    save(fig, "fig_cumulative_vs_bump.pdf")


# ---------------------------------------------------------------------------
# Figure 5 -- window extraction
# ---------------------------------------------------------------------------


def figure_windows() -> None:
    _, day = example_day()
    # Day-scoped on purpose: the anchors drawn here are the ones this day's own
    # events generate.  The fitter runs the same call over a subject's whole
    # record at once, which is what gives it the pooled trajectory count.
    windows = extract_windows(day, WindowSelection())

    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    tidy(ax)
    times = day["EventDateTime"]
    ax.plot(times, day["CGM"], color=INK, lw=1.2, zorder=3)
    top = float(day["CGM"].max())
    ax.set_ylim(top=top * 1.22)

    for order, window in enumerate(windows):
        colour = ORANGE if window.anchor_kind == "meal" else AQUA
        start = window.anchor_time
        end = start + pd.Timedelta(minutes=float(window.elapsed_minutes.max()))
        ax.axvspan(start, end, color=colour, alpha=0.11, lw=0, zorder=0)
        ax.axvline(start, color=colour, lw=1.0, zorder=2)
        if window.anchor_kind == "meal":
            label = f"{window.anchor_carb_grams:.0f} g"
        else:
            # The dose that *defines* this anchor, not every unit in the
            # window: total_user_insulin_units also counts the 10-hour
            # history the kernels need, so it is the same for both windows.
            at_anchor = np.isclose(window.user_insulin_at_anchor_minutes, 0.0)
            label = f"{window.user_insulin_units[at_anchor].sum():.1f} U"
        ax.annotate(
            label, (start, top * 1.195), xytext=(2, -11 * (order % 3)),
            textcoords="offset points", fontsize=7.2, color=colour, va="top",
        )

    handles = [
        plt.Line2D([], [], color=ORANGE, lw=4, alpha=0.4, label="meal window (≥10 g)"),
        plt.Line2D([], [], color=AQUA, lw=4, alpha=0.4, label="correction window"),
    ]
    ax.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0),
        ncol=2, fontsize=7.5,
    )
    ax.set_ylabel("CGM (mg/dL)")
    ax.set_xlabel("time of day")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=3))
    n_meal = sum(w.anchor_kind == "meal" for w in windows)
    n_correction = len(windows) - n_meal
    ax.set_title(
        f"Subject {EXAMPLE_PATIENT}, {EXAMPLE_DATE}: "
        f"{n_meal} meal and {n_correction} correction anchors",
        loc="left", pad=18,
    )
    save(fig, "fig_windows.pdf")


# ---------------------------------------------------------------------------
# Figure 6 -- the design matrix and the decomposition it produces
# ---------------------------------------------------------------------------


def figure_design_and_decomposition() -> None:
    data, _ = example_day()
    all_windows = extract_windows(data, WindowSelection())
    meals = [w for w in all_windows if w.anchor_kind == "meal"]
    if not meals:
        raise SystemExit("no meal windows for the example subject")

    # Gains come from the subject's own pooled least-squares solution at the
    # default shape parameters, not from the illustrative defaults: with the
    # defaults a 45 g meal predicts a +470 mg/dL excursion, which would make
    # the decomposition unreadable and misrepresent what the model does.
    shape = GlucoseResponseParameters().shape_vector
    _, three_gains = _gain_standard_error(data, pooled_selection(True), shape)
    # with_gains expects four values; the reversion gain is zero (term off).
    parameters = GlucoseResponseParameters().with_gains(np.append(three_gains, 0.0))

    # Show a *representative* window, not the best-fitting one: of the meal
    # windows carrying a substantial meal, take the one whose RMSE is the
    # median.  Picking the best would flatter the model.
    substantial = [w for w in meals if w.anchor_carb_grams >= 25.0] or meals
    scored = sorted(
        substantial,
        key=lambda w: float(
            np.sqrt(np.mean((predict_window(w, parameters) - w.observed_glucose) ** 2))
        ),
    )
    window = scored[len(scored) // 2]
    window_rmse = float(
        np.sqrt(np.mean((predict_window(window, parameters) - window.observed_glucose) ** 2))
    )
    columns = design_matrix(window, shape)
    components = predict_window_components(window, parameters)
    elapsed = window.elapsed_minutes

    fig = plt.figure(figsize=(6.8, 3.1))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.3)
    # Each design column gets its own axis: they carry different units and
    # differ by two orders of magnitude, so sharing one y-axis would hide
    # three of the four.
    inner = outer[0].subgridspec(4, 1, hspace=0.25)

    specification = [
        (ORANGE, "solid", "carbohydrate (g)"),
        (AQUA, "solid", "user insulin (U)"),
        (AQUA, (0, (2, 1.4)), "closed-loop (U)"),
        (GRAY, (0, (1, 1.4)), "reversion"),
    ]
    for index, (colour, style, label) in enumerate(specification):
        ax = tidy(fig.add_subplot(inner[index]))
        ax.plot(elapsed, columns[:, index], color=colour, ls=style, lw=1.2)
        ax.axhline(0, color=GRAY, lw=0.6)
        ax.set_ylabel(label, fontsize=6.4, rotation=0, ha="right", va="center")
        ax.tick_params(labelsize=6.2)
        ax.grid(False)
        if index < 3:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("minutes since anchor", fontsize=7.5)
        if index == 0:
            ax.set_title("Columns of $X$", loc="left", fontsize=9)

    ax = tidy(fig.add_subplot(outer[1]))
    ax.plot(elapsed, window.observed_glucose, color=INK, lw=1.5, label="observed CGM")
    ax.plot(elapsed, components["prediction"], color=BLUE, lw=1.5, label="model")
    ax.plot(
        elapsed, window.baseline_glucose + components["g_food"],
        color=ORANGE, lw=1.0, label="carbohydrate term",
    )
    ax.plot(
        elapsed, window.baseline_glucose + components["g_insulin"],
        color=AQUA, lw=1.0, label="insulin term",
    )
    ax.plot(
        elapsed, window.baseline_glucose + components["g_reversion"],
        color=GRAY, lw=1.0, ls=(0, (1, 1.4)), label="reversion term",
    )
    ax.axhline(window.baseline_glucose, color=GRAY, lw=0.7, ls=":")
    ax.set_xlabel("minutes since anchor")
    ax.set_ylabel("glucose (mg/dL)")
    ax.set_title(
        f"{window.anchor_carb_grams:.0f} g, median-RMSE window "
        f"({window_rmse:.0f} mg/dL)",
        loc="left",
    )
    ax.legend(loc="lower right", fontsize=7.0)
    save(fig, "fig_design_decomposition.pdf")


# ---------------------------------------------------------------------------
# Figure 7 -- identifiability: collinearity and the residual ridge
# ---------------------------------------------------------------------------


def pooled_selection(include_corrections: bool) -> WindowSelection:
    """Window set for the identifiability comparison.

    Quiet windows are excluded from both arms so the only difference between
    them is the presence of correction-anchored trajectories.
    """
    return WindowSelection(
        include_correction_windows=include_corrections,
        include_quiet_windows=False,
    )


def _pooled_system(
    data: pd.DataFrame, selection: WindowSelection, shape: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The fitter's own weighted pooled system, via its public entry points.

    Reproducing the stacking here would risk drifting from the estimator; this
    calls ``prepare_fit_data`` and ``design_columns`` directly instead. The
    reversion column is disabled, matching the fitter's default.
    """
    prepared = prepare_fit_data(data, selection)
    flat = prepared.flat
    design = design_columns(flat, shape, include_reversion=False)
    target = flat.observed_glucose - flat.baseline_glucose
    weights = flat.weights
    return design * weights[:, None], target * weights


def _profiled_rss(
    design: np.ndarray, target: np.ndarray, carb_grid: np.ndarray, insulin_grid: np.ndarray
) -> np.ndarray:
    """RSS over a (carb, insulin) grid with the other two gains profiled out.

    NumPy 2.x on Apple's Accelerate BLAS raises spurious divide/overflow
    RuntimeWarnings from ``matmul`` on perfectly finite inputs.  The results
    here are asserted finite below; the filter only silences a false alarm.
    """
    # Column 3 is identically zero with reversion disabled, so only the
    # closed-loop insulin column is concentrated out.
    nuisance = design[:, 2:3]
    rss = np.empty((insulin_grid.size, carb_grid.size))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*matmul.*")
        for row, insulin in enumerate(insulin_grid):
            for column, carb in enumerate(carb_grid):
                partial = target - carb * design[:, 0] - insulin * design[:, 1]
                solution, *_ = np.linalg.lstsq(nuisance, partial, rcond=None)
                residual = partial - nuisance @ solution
                rss[row, column] = float(residual @ residual)
    if not np.all(np.isfinite(rss)):
        raise RuntimeError("non-finite RSS surface; check the pooled design matrix")
    return rss


def _gain_standard_error(
    data: pd.DataFrame, selection: WindowSelection, shape: np.ndarray
) -> tuple[float, np.ndarray]:
    """Unregularised standard error of the insulin gain, and the gain vector.

    Deliberately unregularised: this measures what the *data alone* say about
    the gains, which is the question Section 7 of the write-up asks. The
    fitted values the estimator reports include the ICR prior.

    Same spurious Accelerate ``matmul`` warning as :func:`_profiled_rss`; the
    returned value is asserted finite.
    """
    design, target = _pooled_system(data, selection, shape)
    active = design[:, :3]  # reversion column is zero and would be singular
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*matmul.*")
        gains, *_ = np.linalg.lstsq(active, target, rcond=None)
        residual = target - active @ gains
        variance = float(residual @ residual) / (target.size - active.shape[1])
    covariance = np.linalg.inv(active.T @ active)
    standard_error = float(np.sqrt(variance * covariance[1, 1]))
    if not np.isfinite(standard_error):
        raise RuntimeError("non-finite standard error; check the pooled design matrix")
    return standard_error, gains


def figure_identifiability() -> None:
    data = load_patient_data(ROOT, EXAMPLE_PATIENT)
    meal_only = pooled_selection(include_corrections=False)
    with_corrections = pooled_selection(include_corrections=True)
    n_meal = len(extract_windows(data, meal_only))
    n_all = len(extract_windows(data, with_corrections))

    fig, axes = plt.subplots(
        1, 3, figsize=(6.9, 2.45), gridspec_kw={"wspace": 0.3, "width_ratios": [1, 1, 1]}
    )

    # (a) the collinearity itself
    ax = tidy(axes[0])
    carbs = pd.to_numeric(data["CarbSize"], errors="coerce")
    bolus = pd.to_numeric(data["TotalBolusInsulinDelivered"], errors="coerce")
    meal_rows = carbs.notna() & (carbs > 0) & bolus.notna() & (bolus > 0)
    ax.scatter(
        carbs[meal_rows], bolus[meal_rows], s=9, color=ORANGE,
        alpha=0.45, edgecolors="none",
    )
    slope = float(np.polyfit(carbs[meal_rows], bolus[meal_rows], 1)[0])
    grid = np.linspace(0, float(carbs[meal_rows].max()), 20)
    ax.plot(grid, slope * grid, color=INK, lw=1.0, ls="--")
    correlation = float(carbs[meal_rows].corr(bolus[meal_rows]))
    ax.set_xlabel("carbohydrate (g)")
    ax.set_ylabel("meal bolus (U)")
    ax.set_title(f"(a) Subject {EXAMPLE_PATIENT}, $r={correlation:.2f}$", loc="left")
    ax.text(
        0.04, 0.95, f"ICR $\\approx$ {1 / slope:.0f} g/U", transform=ax.transAxes,
        fontsize=7.5, color=INK, va="top",
    )

    # The grid reaches below zero deliberately.  On meal windows alone the
    # unregularised optimum for this subject has a *negative* carb sensitivity,
    # which is the plainest possible statement of the identifiability problem;
    # clipping the axis at zero would hide it.
    carb_grid = np.linspace(-0.75, 2.2, 130)
    insulin_grid = np.linspace(0.0, 32.0, 130)
    shape = GlucoseResponseParameters().shape_vector
    icr = 1.0 / slope

    for index, (selection, title) in enumerate(
        [
            (meal_only, f"(b) meals only, $n={n_meal}$"),
            (with_corrections, f"(c) $+$ corrections, $n={n_all}$"),
        ]
    ):
        ax = tidy(axes[index + 1])
        design, target = _pooled_system(data, selection, shape)
        rss = _profiled_rss(design, target, carb_grid, insulin_grid)
        relative = rss / rss.min()
        ax.contourf(
            carb_grid, insulin_grid, relative,
            levels=np.linspace(1.0, 1.08, 10), cmap="Blues_r", alpha=0.95, extend="max",
        )
        ax.contour(
            carb_grid, insulin_grid, relative,
            levels=[1.005, 1.02, 1.05], colors=[INK], linewidths=0.45,
        )
        standard_error, gains = _gain_standard_error(data, selection, shape)
        ax.axvline(0.0, color=GRAY, lw=0.8)
        ax.plot(gains[0], gains[1], "o", color=ORANGE, ms=5, zorder=5)
        # The clinical-prior direction: insulin_sensitivity = ICR * carb_sensitivity.
        ax.plot(carb_grid, icr * carb_grid, color=ORANGE, lw=1.1, ls=(0, (3, 2)))
        if gains[0] < 0:
            ax.annotate(
                "optimum at negative\ncarb sensitivity",
                (gains[0], gains[1]), xytext=(10, -34), textcoords="offset points",
                fontsize=7.0, color=INK, va="top",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.85),
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.6),
            )
        ax.set_xlabel("carb sens. (mg/dL per g)")
        if index == 0:
            ax.set_ylabel("insulin sens. (mg/dL per U)")
        else:
            ax.tick_params(labelleft=False)
        ax.set_xlim(carb_grid.min(), carb_grid.max())
        ax.set_ylim(insulin_grid.min(), insulin_grid.max())
        ax.set_title(title, loc="left")
        ax.text(
            0.96, 0.94, f"SE$_{{\\mathrm{{ins}}}}$ = {standard_error:.2f}",
            transform=ax.transAxes, fontsize=7.5, color=INK, ha="right", va="top",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.85),
        )
        if index == 1:
            ax.annotate(
                "500/1800 prior", (1.45, icr * 1.45), xytext=(6, -2),
                textcoords="offset points", fontsize=7.2, color=ORANGE,
                ha="left", va="top", rotation=0,
            )

    axes[1].sharey(axes[2])
    save(fig, "fig_identifiability.pdf")


def compute_identifiability() -> None:
    """Per-subject SE of the insulin gain, with and without correction windows.

    Writes ``doc/figures/identifiability.json``.  This is the evidence behind
    the claim that correction-anchored windows are worth keeping; the shape
    parameters are held at their defaults so that only the window set differs.
    """
    shape = GlucoseResponseParameters().shape_vector
    records = []
    for patient in range(1, 26):
        try:
            data = load_patient_data(ROOT, patient)
        except (FileNotFoundError, ValueError):
            continue
        meal_only = pooled_selection(include_corrections=False)
        with_corrections = pooled_selection(include_corrections=True)
        meal_windows = extract_windows(data, meal_only)
        all_windows = extract_windows(data, with_corrections)
        n_correction = len(all_windows) - len(meal_windows)
        record = {
            "p": patient,
            "n_meal": len(meal_windows),
            "n_corr": n_correction,
            "se_m": None,
            "se_a": None,
        }
        if len(meal_windows) >= 10 and n_correction >= 1:
            se_meal, gains_meal = _gain_standard_error(data, meal_only, shape)
            se_all, gains_all = _gain_standard_error(data, with_corrections, shape)
            record.update(
                se_m=se_meal, se_a=se_all,
                isf_m=float(gains_meal[1]), isf_a=float(gains_all[1]),
                csf_a=float(gains_all[0]),
            )
        records.append(record)
    (FIGURES / "identifiability.json").write_text(json.dumps(records, indent=1))
    usable = [r for r in records if r["se_m"]]
    reduction = [100.0 * (1.0 - r["se_a"] / r["se_m"]) for r in usable]
    print(
        f"  identifiability: {len(usable)} subjects usable, "
        f"SE reduction median {np.median(reduction):.1f}% "
        f"({min(reduction):.1f}% to {max(reduction):.1f}%), "
        f"improved in {sum(1 for x in reduction if x > 0)}/{len(usable)}"
    )


def figure_correction_value() -> None:
    """What correction windows buy, across the whole cohort."""
    records = json.loads((FIGURES / "identifiability.json").read_text())
    usable = [r for r in records if r.get("se_m")]
    frame = pd.DataFrame(usable)
    frame["reduction"] = 100.0 * (1.0 - frame["se_a"] / frame["se_m"])
    frame = frame.sort_values("reduction")

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.3), gridspec_kw={"wspace": 0.3})

    ax = tidy(axes[0])
    positions = np.arange(len(frame))
    colours = [AQUA if value > 0 else ORANGE for value in frame["reduction"]]
    ax.bar(positions, frame["reduction"], color=colours, width=0.7)
    ax.axhline(0, color=GRAY, lw=0.8)
    median = float(frame["reduction"].median())
    ax.axhline(median, color=INK, lw=0.9, ls="--")
    ax.annotate(
        f"median {median:.0f}%", (len(frame) - 0.4, median), xytext=(0, 4),
        textcoords="offset points", ha="right", fontsize=7.5, color=INK,
    )
    ax.set_xticks(positions)
    ax.set_xticklabels(frame["p"].astype(int), fontsize=6.2)
    ax.set_xlabel("subject")
    ax.set_ylabel("reduction in SE (%)")
    ax.set_title("(a) Per subject", loc="left")

    ax = tidy(axes[1])
    ax.scatter(
        frame["n_corr"], frame["reduction"], s=18, color=BLUE,
        alpha=0.85, edgecolors="none",
    )
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("correction windows available (log)")
    ax.set_ylabel("reduction in SE (%)")
    ax.set_title("(b) Against how many are available", loc="left")
    save(fig, "fig_correction_value.pdf")


def figure_collinearity_cohort() -> None:
    survey = json.loads((FIGURES / "survey.json").read_text())
    per_subject = pd.DataFrame(survey["per_subject"])

    # --- the across-subject view of the same problem ----------------------
    fig, ax = plt.subplots(figsize=(6.6, 2.2))
    tidy(ax)
    ordered = per_subject.sort_values("carb_bolus_corr")
    positions = np.arange(len(ordered))
    ax.bar(positions, ordered["carb_bolus_corr"], color=BLUE, width=0.68)
    ax.set_xticks(positions)
    ax.set_xticklabels(ordered["patient"].astype(int), fontsize=6.5)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("subject")
    ax.set_ylabel("corr(carbs, bolus)")
    ax.set_title(
        "Carbohydrate and meal insulin are near-collinear in every subject",
        loc="left",
    )
    median = float(ordered["carb_bolus_corr"].median())
    ax.axhline(median, color=ORANGE, lw=1.0, ls="--")
    ax.annotate(
        f"median {median:.2f}", (len(ordered) - 0.4, median), xytext=(0, 4),
        textcoords="offset points", ha="right", fontsize=7.5, color=ORANGE,
    )
    save(fig, "fig_collinearity_by_subject.pdf")


# ---------------------------------------------------------------------------
# Figure 8 -- cohort description
# ---------------------------------------------------------------------------


def figure_cohort() -> None:
    survey = json.loads((FIGURES / "survey.json").read_text())
    frame = pd.DataFrame(survey["per_subject"]).sort_values("time_in_range")

    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.3), gridspec_kw={"wspace": 0.34})

    ax = tidy(axes[0])
    ax.hist(frame["n_days"], bins=12, color=BLUE)
    ax.set_xlabel("days of record")
    ax.set_ylabel("subjects")
    ax.set_title("(a) Record length", loc="left", pad=16)

    ax = tidy(axes[1])
    positions = np.arange(len(frame))
    ax.bar(positions, frame["time_below_70"], color=ORANGE, width=0.8, label="<70")
    ax.bar(
        positions, frame["time_in_range"], bottom=frame["time_below_70"],
        color=AQUA, width=0.8, label="70–180",
    )
    ax.bar(
        positions, frame["time_above_180"],
        bottom=frame["time_below_70"] + frame["time_in_range"],
        color=GRAY, width=0.8, label=">180",
    )
    ax.set_xticks([])
    ax.set_ylim(0, 1)
    ax.set_xlabel("subjects, ordered by time in range")
    ax.set_ylabel("fraction of readings")
    ax.set_title("(b) Glycaemic control", loc="left", pad=16)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=6.6, ncol=3,
        columnspacing=1.0, handlelength=1.2,
    )

    ax = tidy(axes[2])
    ax.scatter(
        frame["n_meal_windows"], frame["n_correction_windows"],
        s=16, color=BLUE, alpha=0.8, edgecolors="none",
    )
    ax.set_xlabel("meal windows")
    ax.set_ylabel("correction windows")
    ax.set_title("(c) Usable trajectories", loc="left", pad=16)
    save(fig, "fig_cohort.pdf")


def main() -> None:
    print("Building figures...")
    figure_raw_day()
    figure_basal_cleaning()
    figure_kernels()
    figure_cumulative_vs_bump()
    figure_windows()
    figure_design_and_decomposition()
    figure_cohort()
    figure_collinearity_cohort()
    figure_identifiability()
    compute_identifiability()
    figure_correction_value()
    print("Done.")


if __name__ == "__main__":
    main()
