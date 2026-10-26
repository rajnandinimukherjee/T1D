"""Fit and persist subject-specific CBG response parameters.

The model in :mod:`cbg_model_analysis` is linear in its gains
(``carb_sensitivity``, ``insulin_sensitivity``, ``insulin_sensitivity_auto``,
and the optional ``reversion_fraction``) and nonlinear in only two shape
parameters (three with reversion enabled).  This module
exploits that split -- *variable projection*: for any candidate set of shapes
the gains follow in closed form from a small bounded linear solve, so the
nonlinear search runs in three dimensions instead of seven.  That is both
faster and far better conditioned than optimising all seven jointly, which
previously drove 2.1 parameters per subject onto their bounds.

The hard part is not the optimiser, it is identifiability.  Carbohydrate and
insulin enter almost proportionally -- a meal is bolused in proportion to its
size, giving ``corr(carbs, meal bolus)`` between 0.47 and 0.94 across these
subjects -- so the pooled residual has a long flat ridge along which a larger
carbohydrate effect trades against a larger insulin effect.  Three deliberate
choices work against that ridge:

* **Correction windows.**  A user bolus with no carbohydrate near it informs
  ``insulin_sensitivity`` alone.  These are the cleanest evidence available
  and the previous fitter ignored them entirely.
* **A carbohydrate-ratio prior.**  The clinical rules of 500 and 1800 give
  ``ICR = 500 / TDD`` and ``ISF = 1800 / TDD``, so the implied rise per gram
  ``ISF / ICR`` is about 3.6 mg/dL/g whatever the total daily dose.  The
  subject's own carbohydrate ratio, read off their meal boluses, therefore
  pins the *ratio* of the two gains even when the data cannot.  It enters as
  one extra row of the linear solve, acting on exactly the degenerate
  direction, and its strength is tunable (``icr_prior_strength=0`` disables).
* **A separate closed-loop gain.**  AID basal and automatic boluses are
  delivered *because* glucose is high, so a gain fitted to them is confounded
  by the controller's feedback.  Giving them their own column keeps that out
  of ``insulin_sensitivity``.

Fits are reported with identifiability diagnostics and against a flat-line
baseline, because a pooled in-sample RMSE on tens of thousands of correlated
points is not on its own evidence that a model works.

This remains a descriptive model.  Its output must never be used to calculate
an insulin dose.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:  # Support both ``python AZTID/...`` and module use.
    from .cbg_model_analysis import (
        CARB_PEAK_PRESETS,
        INSULIN_PEAK_PRESETS,
        FlatDesign,
        GlucoseResponseParameters,
        ResponseWindow,
        WindowSelection,
        combine_columns,
        design_columns,
        extract_windows,
        flatten_windows,
        resolve_peak_minutes,
    )
except ImportError:  # pragma: no cover - exercised when run as a file.
    from cbg_model_analysis import (
        CARB_PEAK_PRESETS,
        INSULIN_PEAK_PRESETS,
        FlatDesign,
        GlucoseResponseParameters,
        ResponseWindow,
        WindowSelection,
        combine_columns,
        design_columns,
        extract_windows,
        flatten_windows,
        resolve_peak_minutes,
    )


PARAMETER_STORE_NAME = "Optimized CBG Model Parameters"

# Version 2 changed the model structure (cumulative rather than transient
# response curves) and the parameter set, so version 1 files cannot be read.
# Version 3 moved the two response shapes out of the fitted set and into
# hyperparameters read from the literature, so a version-2 record's
# ``food_peak_minutes`` and ``insulin_peak_minutes`` mean something different
# -- a search result rather than a setting -- and its gains were fitted
# against different kernels.
FIT_SCHEMA_VERSION = 3

SHAPE_NAMES = ("food_peak_minutes", "insulin_peak_minutes", "reversion_tau_minutes")
GAIN_NAMES = (
    "carb_sensitivity",
    "insulin_sensitivity",
    "insulin_sensitivity_auto",
    "reversion_fraction",
)

# Shape bounds span the physiological literature generously: Hovorka reports
# t_max,G of 40 minutes for carbohydrate, and clamp studies put rapid-analogue
# t(GIR_max) between 94 and 145 minutes depending on the site, but mixed
# real-world meals and varied sites push both wider.  These bounds apply only
# when ``fit_shapes=True``; by default the shapes are hyperparameters and
# never enter the search, so they cannot land on a bound at all.
SHAPE_LOWER = np.array([15.0, 20.0, 60.0])
SHAPE_UPPER = np.array([180.0, 300.0, 480.0])

# Gains: all four are non-negative, and all have a finite ceiling far outside
# the physiological range.  Finite bounds matter for two reasons -- scipy's
# BVLS misbehaves numerically with infinite bounds, and a ceiling turns a
# runaway fit into a visible pinned parameter rather than a silent absurdity.
# Note there is no positive *floor* on insulin sensitivity, unlike the
# previous fitter, whose floor of 1.0 left subject 16 unable to reach the
# flat-line solution that would have beaten its fit.
GAIN_LOWER = np.array([0.0, 0.0, 0.0, 0.0])
GAIN_UPPER = np.array([30.0, 300.0, 300.0, 1.0])

# Starting shapes for the multistart.  A single start on a non-convex,
# collinear surface lands in whichever local minimum it happens to face.
_SHAPE_STARTS = tuple(
    np.array([food_peak, insulin_peak, 150.0])
    for food_peak in (30.0, 80.0)
    for insulin_peak in (60.0, 140.0)
)

# With the reversion term off, its time constant is unidentified, so it is
# held at its default instead of being searched over.  These apply only under
# ``fit_shapes=True``; the default frees nothing and solves the gains alone.
_FREE_SHAPES_WITH_REVERSION = (0, 1, 2)
_FREE_SHAPES_WITHOUT_REVERSION = (0, 1)
_NO_FREE_SHAPES: tuple[int, ...] = ()

# Plausible range for a carbohydrate ratio read off the subject's own dosing,
# in grams per unit.  Values outside it indicate a units problem rather than
# an unusual patient, and the prior is skipped.
_CARB_RATIO_BOUNDS = (1.0, 40.0)


class InsufficientMealDataError(ValueError):
    """Raised when a subject has no usable anchored CGM trajectories."""


@dataclass(frozen=True)
class _DirectSolve:
    """Stands in for an optimiser result when no shape is being searched.

    With the shapes held at their hyperparameter values the fit is a single
    bounded linear solve, so there is no iteration to report.  Giving it the
    same attribute names as a ``scipy`` result keeps one reporting path
    instead of branching through the metadata assembly.
    """

    cost: float
    success: bool = True
    nfev: int = 0
    message: str = (
        "shapes held at their hyperparameter values; gains solved in closed form"
    )


@dataclass(frozen=True)
class PreparedFitData:
    """Everything the fitter needs for one subject, as plain arrays."""

    flat: FlatDesign
    selection: WindowSelection
    observed_carb_ratio: float | None
    total_daily_dose: float | None
    median_carb_grams: float
    n_days: int

    @property
    def n_windows(self) -> int:
        return self.flat.n_windows

    @property
    def n_observations(self) -> int:
        return self.flat.n_rows

    @property
    def n_meal_windows(self) -> int:
        return sum(1 for w in self.flat.windows if w.anchor_kind == "meal")

    @property
    def n_correction_windows(self) -> int:
        return sum(1 for w in self.flat.windows if w.anchor_kind == "correction")

    @property
    def n_quiet_windows(self) -> int:
        return sum(1 for w in self.flat.windows if w.anchor_kind == "quiet")


# --------------------------------------------------------------------------
# Subject-level therapy estimates, used as priors and sanity anchors
# --------------------------------------------------------------------------


def estimate_carb_ratio(data: pd.DataFrame, match_minutes: float = 20.0) -> float | None:
    """Grams of carbohydrate per unit of insulin, from the subject's dosing.

    This reads the subject's effective carbohydrate ratio off what they
    actually did: for each meal, the user-initiated insulin given close to it,
    divided into the carbohydrate entered.  The median over meals is robust to
    the occasional meal that was deliberately under- or over-bolused.
    """
    if "CarbSize" not in data.columns or "TotalBolusInsulinDelivered" not in data.columns:
        return None
    carbs = pd.to_numeric(data["CarbSize"], errors="coerce")
    bolus = pd.to_numeric(data["TotalBolusInsulinDelivered"], errors="coerce")
    is_auto = (
        data["bolus_is_automatic"].fillna(False).to_numpy(dtype=bool)
        if "bolus_is_automatic" in data.columns
        else np.zeros(len(data), dtype=bool)
    )
    meal_mask = carbs.gt(0).to_numpy(dtype=bool)
    user_mask = bolus.gt(0).to_numpy(dtype=bool) & ~is_auto
    if not meal_mask.any() or not user_mask.any():
        return None

    times = data["EventDateTime"].to_numpy(dtype="datetime64[ns]")
    meal_times = times[meal_mask]
    meal_carbs = carbs.to_numpy(dtype=float)[meal_mask]
    dose_times = times[user_mask]
    dose_units = bolus.to_numpy(dtype=float)[user_mask]
    tolerance = np.timedelta64(int(match_minutes * 60), "s")

    ratios: list[float] = []
    for meal_time, grams in zip(meal_times, meal_carbs, strict=True):
        near = (dose_times >= meal_time - tolerance) & (dose_times <= meal_time + tolerance)
        units = float(dose_units[near].sum())
        if units > 0:
            ratios.append(grams / units)
    if not ratios:
        return None
    ratio = float(np.median(ratios))
    low, high = _CARB_RATIO_BOUNDS
    return ratio if low <= ratio <= high else None


def estimate_total_daily_dose(data: pd.DataFrame) -> float | None:
    """Mean units of insulin per day, bolus plus basal."""
    if "date" not in data.columns:
        return None
    n_days = int(data["date"].nunique())
    if n_days == 0:
        return None
    total = 0.0
    if "TotalBolusInsulinDelivered" in data.columns:
        bolus = pd.to_numeric(data["TotalBolusInsulinDelivered"], errors="coerce")
        total += float(bolus[bolus.gt(0)].sum())
    if "basal_units_delivered" in data.columns:
        total += float(
            pd.to_numeric(data["basal_units_delivered"], errors="coerce").fillna(0).sum()
        )
    return total / n_days if total > 0 else None


# --------------------------------------------------------------------------
# Preparation
# --------------------------------------------------------------------------


def prepare_fit_data(
    data: pd.DataFrame,
    selection: WindowSelection | None = None,
    equal_window_weight: bool = True,
) -> PreparedFitData:
    """Build every usable window for one subject and flatten it for fitting."""
    if selection is None:
        selection = WindowSelection()
    required = {"EventDateTime", "CGM", "date"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(
            f"data is missing required column(s): {', '.join(sorted(missing))}"
        )
    windows = extract_windows(data, selection)
    if not windows:
        raise InsufficientMealDataError(
            "No anchored CGM trajectories met the selection criteria "
            f"(min_carb_grams={selection.min_carb_grams:g}, "
            f"min_coverage={selection.min_coverage:g})."
        )
    carbs = pd.to_numeric(data.get("CarbSize"), errors="coerce") if "CarbSize" in data else None
    median_carbs = (
        float(carbs[carbs.gt(0)].median()) if carbs is not None and carbs.gt(0).any() else 50.0
    )
    return PreparedFitData(
        flat=flatten_windows(windows, equal_window_weight=equal_window_weight),
        selection=selection,
        observed_carb_ratio=estimate_carb_ratio(data),
        total_daily_dose=estimate_total_daily_dose(data),
        median_carb_grams=median_carbs,
        n_days=int(data["date"].nunique()),
    )


def split_by_day(
    prepared: PreparedFitData, holdout_every: int = 4
) -> tuple[PreparedFitData, PreparedFitData]:
    """Split windows into train and test sets by calendar day.

    Splitting by day rather than by window keeps a meal's own neighbours out
    of the test set: consecutive windows overlap, so a random split would leak
    almost identical observations across the boundary.
    """
    if holdout_every < 2:
        raise ValueError("holdout_every must be at least 2")
    days = sorted({window.day for window in prepared.flat.windows})
    test_days = set(days[::holdout_every])
    train = [w for w in prepared.flat.windows if w.day not in test_days]
    test = [w for w in prepared.flat.windows if w.day in test_days]
    if not train or not test:
        raise InsufficientMealDataError(
            "Not enough distinct days to hold any out for validation."
        )
    equal_weight = not np.allclose(prepared.flat.weights, 1.0)

    def rebuild(windows: list[ResponseWindow]) -> PreparedFitData:
        return PreparedFitData(
            flat=flatten_windows(windows, equal_window_weight=equal_weight),
            selection=prepared.selection,
            observed_carb_ratio=prepared.observed_carb_ratio,
            total_daily_dose=prepared.total_daily_dose,
            median_carb_grams=prepared.median_carb_grams,
            n_days=len({w.day for w in windows}),
        )

    return rebuild(train), rebuild(test)


# --------------------------------------------------------------------------
# Variable projection: gains in closed form, shapes by search
# --------------------------------------------------------------------------


def _prior_row(prepared: PreparedFitData, strength: float) -> tuple[np.ndarray, float] | None:
    """One linear constraint tying the gain ratio to the subject's own ICR.

    ``carb_sensitivity - insulin_sensitivity / ICR = 0`` is the rules-of-500-
    and-1800 relation.  Scaling by a typical meal size puts the row in the
    same mg/dL units as the data residuals; scaling by ``sqrt(n_windows)``
    keeps its influence proportional as the amount of data grows, so
    ``strength`` means roughly "how many windows is this belief worth".
    """
    if strength <= 0 or not prepared.observed_carb_ratio:
        return None
    scale = strength * np.sqrt(prepared.n_windows) * prepared.median_carb_grams
    row = np.array([1.0, -1.0 / prepared.observed_carb_ratio, 0.0, 0.0]) * scale
    return row, 0.0


def solve_gains(
    prepared: PreparedFitData,
    shape: np.ndarray,
    icr_prior_strength: float = 0.0,
    use_reversion: bool = False,
    bounded: bool = True,
) -> np.ndarray:
    """Best gains for a fixed set of shape parameters, in closed form.

    A bounded linear least squares over four unknowns.  Because this is exact
    rather than iterative, the outer search never has to explore the gain
    directions -- which is where the previous fitter spent its evaluations and
    where the collinearity bites hardest.

    The unconstrained solution is tried first and accepted whenever it already
    satisfies the bounds, which it usually does; the bounded solver is an
    order of magnitude slower and is only worth paying for when a gain
    genuinely wants to leave the physiological range.
    """
    columns = design_columns(prepared.flat, shape, use_reversion)
    weights = prepared.flat.weights
    target = prepared.flat.observed_glucose - prepared.flat.baseline_glucose
    matrix = columns * weights[:, None]
    vector = target * weights

    prior = _prior_row(prepared, icr_prior_strength)
    if prior is not None:
        row, value = prior
        matrix = np.vstack([matrix, row])
        vector = np.append(vector, value)

    gains, *_ = np.linalg.lstsq(matrix, vector, rcond=None)
    if not bounded:
        # The unconstrained solution is diagnostic in its own right: a gain
        # that wants to be negative is the model saying carbohydrate lowers
        # glucose, or insulin raises it.  That is never physiology, it is
        # always a sign that the windows feeding it are mislabelled, and the
        # bounded solve hides it by clipping to zero.
        return gains
    if np.all(np.isfinite(gains)) and np.all(gains >= GAIN_LOWER) and np.all(
        gains <= GAIN_UPPER
    ):
        return gains

    from scipy.optimize import lsq_linear

    return lsq_linear(matrix, vector, bounds=(GAIN_LOWER, GAIN_UPPER), method="bvls").x


def weighted_residuals(
    prepared: PreparedFitData,
    parameters: GlucoseResponseParameters,
    use_reversion: bool = True,
) -> np.ndarray:
    """Per-observation weighted residuals for a full parameter set."""
    columns = design_columns(prepared.flat, parameters.shape_vector, use_reversion)
    predicted = prepared.flat.baseline_glucose + combine_columns(
        columns, parameters.gain_vector
    )
    return (predicted - prepared.flat.observed_glucose) * prepared.flat.weights


def evaluate_parameters(
    prepared: PreparedFitData,
    parameters: GlucoseResponseParameters,
    use_reversion: bool = True,
) -> dict[str, float | int]:
    """Unweighted error metrics, plus the flat-line baseline for comparison.

    ``rmse_flat`` is the error of predicting that glucose simply stays at its
    anchor value.  ``skill`` is the fractional improvement over that.  A model
    with a respectable-looking RMSE and a negative skill is not working, which
    is how the previous version's subject 16 fit passed review.
    """
    columns = design_columns(prepared.flat, parameters.shape_vector, use_reversion)
    predicted = prepared.flat.baseline_glucose + combine_columns(
        columns, parameters.gain_vector
    )
    observed = prepared.flat.observed_glucose
    error = predicted - observed
    flat_error = prepared.flat.baseline_glucose - observed
    rmse = float(np.sqrt(np.mean(np.square(error))))
    rmse_flat = float(np.sqrt(np.mean(np.square(flat_error))))
    return {
        "n": int(error.size),
        "n_windows": prepared.n_windows,
        "mae": float(np.mean(np.abs(error))),
        "rmse": rmse,
        "rmse_flat": rmse_flat,
        "skill_vs_flat": float(1.0 - rmse / rmse_flat) if rmse_flat > 0 else float("nan"),
    }


def _gain_standard_errors(
    prepared: PreparedFitData,
    shape: np.ndarray,
    residuals: np.ndarray,
    use_reversion: bool = True,
) -> tuple[np.ndarray, float, float]:
    """Approximate gain standard errors, condition number, and gain correlation.

    Conditional on the fitted shapes, so these understate the true
    uncertainty; they are reported to expose the carbohydrate/insulin ridge,
    not as inferential statistics.
    """
    columns = design_columns(prepared.flat, shape, use_reversion) * prepared.flat.weights[:, None]
    # With reversion off its column is identically zero, which would make the
    # design rank-deficient and the condition number infinite.  Diagnose only
    # the columns actually in play.
    n_active = 4 if use_reversion else 3
    columns = columns[:, :n_active]
    n_rows, n_gains = columns.shape
    condition = float(np.linalg.cond(columns))
    try:
        # pinv rather than inv: SVD-based, tolerant of a near-singular Gram
        # matrix (which a badly identified subject will produce) and free of
        # the spurious BLAS warnings noted in combine_columns.
        gram_inverse = np.linalg.pinv(columns.T @ columns)
    except np.linalg.LinAlgError:
        return np.full(4, np.nan), condition, float("nan")
    dof = max(n_rows - n_gains, 1)
    variance = float(np.sum(np.square(residuals)) / dof)
    errors = np.full(4, np.nan)
    errors[:n_active] = np.sqrt(np.clip(np.diag(gram_inverse) * variance, 0.0, None))
    # Correlation between the carbohydrate and user-insulin estimates: the
    # single number that says how entangled the two effects remain.
    denominator = np.sqrt(gram_inverse[0, 0] * gram_inverse[1, 1])
    correlation = (
        float(gram_inverse[0, 1] / denominator) if denominator > 0 else float("nan")
    )
    return errors, condition, correlation


def fit_glucose_response_parameters(
    data: pd.DataFrame,
    selection: WindowSelection | None = None,
    icr_prior_strength: float = 8.0,
    holdout_every: int = 4,
    max_nfev: int = 200,
    multistart: bool = True,
    use_reversion: bool = False,
    carb_peak: str | float | None = None,
    insulin_peak: str | float | None = None,
    fit_shapes: bool = False,
) -> tuple[GlucoseResponseParameters, dict[str, Any]]:
    """Fit one subject's response gains, with the response shapes held fixed.

    ``carb_peak`` and ``insulin_peak`` are the model's two hyperparameters:
    where the carbohydrate appearance rate and the insulin action rate peak,
    in minutes.  Each takes a preset name (``"fast"``/``"mixed"``/``"slow"``,
    ``"ultra_rapid"``/``"rapid"``/``"regular"``) or an explicit number, and
    defaults to the literature value in ``CARB_PEAK_PRESETS`` and
    ``INSULIN_PEAK_PRESETS``.  They are **not** fitted.

    Setting ``fit_shapes=True`` restores the previous behaviour and searches
    over them.  It is off by default for two reasons.  Both shapes are
    properties of an occasion -- what was eaten, which infusion site, how old
    the set was -- while the fit pools every window a subject has, so what it
    would estimate is an average over a distribution the record cannot
    resolve.  And in practice the search did not return physiology: across
    the 25 subjects it pinned the carbohydrate peak at its 15-minute floor
    for five of them and drove it to 174 minutes for another, which is the
    optimiser soaking up residual along the carbohydrate-insulin ridge.
    Holding the shapes fixed moves that uncertainty out of the parameter
    values, where it was invisible, and into a hyperparameter the reader can
    see and vary.

    With the shapes fixed and reversion off, the whole fit collapses to one
    bounded linear solve: there is no nonlinear search left.

    ``use_reversion`` adds a term for glucose drifting back toward the
    subject's usual level.  It is **off by default**, and that is a deliberate
    choice between two things this model cannot have at once.  Measured on
    subjects 6, 16, 21 and 1, enabling it buys roughly 10 percentage points of
    out-of-sample skill, but it drives ``insulin_sensitivity_auto`` to zero
    and roughly halves both sensitivities: a statistical regression-to-the-
    mean device, which knows only how far the anchor sat from the subject's
    median, out-predicts the recorded insulin and takes over its job.  With it
    off, the closed loop's effect is instead attributed to the insulin the
    pump actually delivered, and ``insulin_sensitivity_auto`` lands close to
    ``insulin_sensitivity`` -- two estimates from independent evidence
    agreeing, which is the stronger signal that the decomposition is real.
    Since these parameters exist to be interpreted, interpretability wins;
    turn it on when prediction alone is the goal.
    """
    try:
        from scipy.optimize import least_squares
    except ImportError as error:  # pragma: no cover - depends on user environment.
        raise RuntimeError(
            "Fitting requires scipy. Install it in the Python environment used "
            "for this project."
        ) from error
    if max_nfev <= 0:
        raise ValueError("max_nfev must be positive")
    if icr_prior_strength < 0:
        raise ValueError("icr_prior_strength must not be negative")

    defaults = GlucoseResponseParameters()
    food_peak = (
        defaults.food_peak_minutes
        if carb_peak is None
        else resolve_peak_minutes(carb_peak, CARB_PEAK_PRESETS)
    )
    insulin_peak_minutes = (
        defaults.insulin_peak_minutes
        if insulin_peak is None
        else resolve_peak_minutes(insulin_peak, INSULIN_PEAK_PRESETS)
    )

    prepared = prepare_fit_data(data, selection)
    template = GlucoseResponseParameters(
        post_meal_window_minutes=prepared.selection.post_meal_window_minutes,
        food_peak_minutes=food_peak,
        insulin_peak_minutes=insulin_peak_minutes,
    )

    if not fit_shapes:
        free = _NO_FREE_SHAPES
    elif use_reversion:
        free = _FREE_SHAPES_WITH_REVERSION
    else:
        free = _FREE_SHAPES_WITHOUT_REVERSION
    fixed_shape = template.shape_vector

    def expand(free_values: np.ndarray) -> np.ndarray:
        """Reinsert the shape parameters that are being held fixed."""
        shape = fixed_shape.copy()
        shape[list(free)] = free_values
        return shape

    def parameters_at(shape: np.ndarray, source: PreparedFitData) -> GlucoseResponseParameters:
        gains = solve_gains(source, shape, icr_prior_strength, use_reversion)
        return template.with_shape(shape).with_gains(gains)

    def objective(free_values: np.ndarray, source: PreparedFitData) -> np.ndarray:
        shape = expand(free_values)
        return weighted_residuals(source, parameters_at(shape, source), use_reversion)

    def run(source: PreparedFitData) -> tuple[np.ndarray, Any]:
        if not free:
            # Nothing to search: the shapes are given, so the gains are the
            # whole fit and one linear solve answers it.
            residuals = weighted_residuals(
                source, parameters_at(fixed_shape, source), use_reversion
            )
                        # np.sum rather than ``residuals @ residuals``: the matmul fast
            # path warns about overflow on long 1-D float arrays in some
            # numpy builds, and the cost here is only ever reported.
            return fixed_shape, _DirectSolve(
                cost=0.5 * float(np.sum(np.square(residuals)))
            )
        starts = _SHAPE_STARTS if multistart else (fixed_shape,)
        best_result = None
        best_cost = np.inf
        for start in starts:
            result = least_squares(
                objective,
                x0=np.clip(start, SHAPE_LOWER, SHAPE_UPPER)[list(free)],
                bounds=(SHAPE_LOWER[list(free)], SHAPE_UPPER[list(free)]),
                args=(source,),
                method="trf",
                x_scale="jac",
                max_nfev=max_nfev,
            )
            if result.cost < best_cost:
                best_cost, best_result = result.cost, result
        assert best_result is not None
        return expand(best_result.x), best_result

    # Hold out whole days where the record is long enough, so the reported
    # performance is out-of-sample rather than a description of the fit.
    holdout: dict[str, Any] | None = None
    try:
        train, test = split_by_day(prepared, holdout_every)
    except InsufficientMealDataError:
        train = test = None
    if train is not None and test is not None:
        train_shape, _ = run(train)
        train_parameters = parameters_at(train_shape, train)
        holdout = {
            "holdout_every_n_days": holdout_every,
            "train": evaluate_parameters(train, train_parameters, use_reversion),
            "test": evaluate_parameters(test, train_parameters, use_reversion),
        }

    shape, result = run(prepared)
    parameters = parameters_at(shape, prepared)
    residuals = weighted_residuals(prepared, parameters, use_reversion)
    errors, condition, gain_correlation = _gain_standard_errors(
        prepared, shape, residuals, use_reversion
    )

    at_bounds = [
        SHAPE_NAMES[index]
        for index in free
        if np.isclose(shape[index], SHAPE_LOWER[index], rtol=1e-3)
        or np.isclose(shape[index], SHAPE_UPPER[index], rtol=1e-3)
    ]
    n_active_gains = 4 if use_reversion else 3
    at_bounds += [
        name
        for name, value, low, high in list(
            zip(GAIN_NAMES, parameters.gain_vector, GAIN_LOWER, GAIN_UPPER, strict=True)
        )[:n_active_gains]
        if np.isclose(value, low, atol=1e-9) or np.isclose(value, high, rtol=1e-6)
    ]

    implied_ratio = (
        float(parameters.insulin_sensitivity / parameters.carb_sensitivity)
        if parameters.carb_sensitivity > 0
        else None
    )

    # A gain with no window that could inform it is not an estimate, however
    # confidently the optimiser returns a number.  Subject 23 records no
    # carbohydrate at all, so its carbohydrate sensitivity is undetermined
    # and must not be read as "this subject does not respond to food".
    unidentified: list[str] = []
    if prepared.n_meal_windows == 0:
        unidentified.append("carb_sensitivity")
    if not any(w.user_insulin_units.size for w in prepared.flat.windows):
        unidentified.append("insulin_sensitivity")
    if not any(w.auto_insulin_units.size for w in prepared.flat.windows):
        unidentified.append("insulin_sensitivity_auto")

    # Where would each gain go without its bound?  A gain the optimiser has
    # pinned at zero may simply be small, or may be a sign reversal held back
    # by the constraint -- and those mean very different things.  Subject 23
    # is the worked example: 386 user boluses, 513 units, and not one gram of
    # carbohydrate recorded.  Its windows are therefore labelled "correction"
    # when in truth they are meals with unlogged food, so the fit sees
    # insulin coinciding with an unexplained rise and wants an insulin
    # sensitivity of -5.8.  Reported as 0.00, that reads as "does not respond
    # to insulin"; reported as a sign reversal, it correctly says the window
    # labels are wrong for this subject.
    unconstrained = solve_gains(
        prepared, shape, icr_prior_strength, use_reversion, bounded=False
    )
    n_active_gains = 4 if use_reversion else 3
    sign_reversed = [
        name
        for index, name in enumerate(GAIN_NAMES[:n_active_gains])
        if np.isclose(parameters.gain_vector[index], GAIN_LOWER[index], atol=1e-9)
        and unconstrained[index] < 0
        and (
            not np.isfinite(errors[index])
            or abs(unconstrained[index]) > errors[index]
        )
    ]

    # Keyed by gain name so a consumer can gate on the gains IT depends on
    # without parsing prose.  A stage that re-solves only carbohydrate and
    # insulin sensitivity should not be refused because a shape parameter or
    # the closed-loop gain hit a bound.
    gain_caveats: dict[str, str] = {}
    for name in unidentified:
        gain_caveats[name] = "no window in this record can inform it"
    for name in sign_reversed:
        gain_caveats[name] = (
            f"unconstrained estimate is {unconstrained[GAIN_NAMES.index(name)]:.2f}, "
            "clipped to its bound; the windows feeding it are probably mislabelled"
        )
    for name in at_bounds:
        # A gain nothing could inform, or one clipped from a sign reversal,
        # already has a more specific reason; don't overwrite it.
        if name in GAIN_NAMES and name not in gain_caveats:
            gain_caveats[name] = (
                "pinned at a bound, so it is a constraint the fit ran into "
                "rather than a value the data determined"
            )
    caveats = [f"{name}: {reason}" for name, reason in gain_caveats.items()]

    if not result.success:
        status = "max_evaluations_reached"
    elif caveats:
        status = "partially_identified"
    else:
        status = "success"

    # Which literature preset, if any, the hyperparameters correspond to.
    # Recorded by name as well as by value so a reader of the JSON can see
    # "rapid analogue" rather than having to recognise 100 minutes.
    def preset_name(value: float, presets: dict[str, float]) -> str | None:
        return next(
            (name for name, minutes in presets.items() if np.isclose(value, minutes)),
            None,
        )

    metadata: dict[str, Any] = {
        "fit_status": status,
        # The shapes are hyperparameters by default, so a record has to say
        # whether its two peak times were read off the literature or searched
        # for -- the numbers look identical either way, and they do not mean
        # the same thing.
        "response_shapes": {
            "source": "fitted" if fit_shapes else "literature",
            "food_peak_minutes": float(parameters.food_peak_minutes),
            "insulin_peak_minutes": float(parameters.insulin_peak_minutes),
            "carb_preset": preset_name(food_peak, CARB_PEAK_PRESETS),
            "insulin_preset": preset_name(insulin_peak_minutes, INSULIN_PEAK_PRESETS),
        },
        "unidentified_parameters": unidentified,
        # One human-readable list covering every reason a number in
        # "parameters" should not be taken at face value.  parameters_at_bounds
        # and unidentified_parameters carry the same facts in machine form, but
        # they sit far from the values; this does not.
        "caveats": caveats,
        "gain_caveats": gain_caveats,
        "optimizer_message": str(result.message),
        "optimizer_evaluations": int(result.nfev),
        "multistart_points": (len(_SHAPE_STARTS) if multistart else 1) if free else 0,
        "n_days": prepared.n_days,
        "n_windows": prepared.n_windows,
        "n_meal_windows": prepared.n_meal_windows,
        "n_correction_windows": prepared.n_correction_windows,
        "n_quiet_windows": prepared.n_quiet_windows,
        "metrics_before": evaluate_parameters(prepared, template, use_reversion),
        "metrics_after": evaluate_parameters(prepared, parameters, use_reversion),
        "holdout": holdout,
        "identifiability": {
            "design_condition_number": condition,
            "carb_insulin_estimate_correlation": gain_correlation,
            # null, not NaN: json.dumps emits a bare NaN token that strict
            # JSON parsers reject, and these files are meant to be readable
            # by things other than Python.
            "gain_standard_errors": {
                name: (float(value) if np.isfinite(value) else None)
                for name, value in zip(GAIN_NAMES, errors, strict=True)
            },
            "parameters_at_bounds": at_bounds,
            "sign_reversed_gains": sign_reversed,
            "unconstrained_gains": {
                name: float(value)
                for name, value in zip(GAIN_NAMES, unconstrained, strict=True)
            },
            # User and closed-loop insulin are the same drug, estimated from
            # independent evidence.  Similar values corroborate the split;
            # a collapsed auto gain means something else absorbed its effect.
            "insulin_sensitivity_ratio_auto_over_user": (
                float(parameters.insulin_sensitivity_auto / parameters.insulin_sensitivity)
                if parameters.insulin_sensitivity > 0
                else None
            ),
            "n_correction_windows": prepared.n_correction_windows,
            "n_quiet_windows": prepared.n_quiet_windows,
        },
        "therapy_estimates": {
            "observed_carb_ratio_g_per_unit": prepared.observed_carb_ratio,
            "total_daily_dose_units": prepared.total_daily_dose,
            "rule_of_1800_isf_mg_dl_per_unit": (
                1800.0 / prepared.total_daily_dose if prepared.total_daily_dose else None
            ),
            "rule_of_500_icr_g_per_unit": (
                500.0 / prepared.total_daily_dose if prepared.total_daily_dose else None
            ),
            "fitted_implied_carb_ratio_g_per_unit": implied_ratio,
        },
        "objective": (
            "weighted pooled anchored-trajectory residuals; gains solved in closed "
            "form per shape (variable projection), shapes by bounded nonlinear "
            "least squares"
            if fit_shapes
            else "weighted pooled anchored-trajectory residuals; shapes held at "
            "their hyperparameter values, gains by one bounded linear solve"
        ),
        "icr_prior_strength": icr_prior_strength,
        "use_reversion": use_reversion,
        "window_selection": asdict(prepared.selection),
        "fitted_parameters": [SHAPE_NAMES[i] for i in free]
        + list(GAIN_NAMES[: 4 if use_reversion else 3]),
    }
    return parameters, metadata


# --------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------


def optimized_parameters_path(parameters_dir: Path | str, patient: int) -> Path:
    """Return the canonical JSON location for one subject's fitted values."""
    return Path(parameters_dir) / f"Subject {patient}.json"


def default_parameters_record(patient: int, *, reason: str | None = None) -> dict[str, Any]:
    """Build a serialisable record when fitting cannot identify a subject."""
    record: dict[str, Any] = {
        "schema_version": FIT_SCHEMA_VERSION,
        "patient": int(patient),
        "fit_status": "insufficient_meal_data" if reason else "not_fitted",
        "parameters": asdict(GlucoseResponseParameters()),
    }
    if reason:
        record["message"] = reason
    return record


def _json_safe(value: Any) -> Any:
    """Replace non-finite floats with null, recursively.

    ``json.dumps`` happily writes bare ``NaN`` and ``Infinity`` tokens, which
    Python reads back but which are not valid JSON and are rejected by strict
    parsers.  These records are meant to be read by other tools, so the
    non-finite values that legitimately arise (a standard error for a gain
    that was not estimated, a condition number for a degenerate design) are
    written as null instead.
    """
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def save_parameters_record(record: dict[str, Any], destination: Path | str) -> Path:
    """Write a human-readable fitting record and return its resolved path."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(record), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return path


def _validate_parameters(parameters: GlucoseResponseParameters) -> None:
    values = np.asarray(list(asdict(parameters).values()), dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("parameters must all be finite")
    if parameters.carb_sensitivity < 0 or parameters.insulin_sensitivity < 0:
        raise ValueError("response sensitivities must not be negative")
    if parameters.food_peak_minutes <= 0 or parameters.insulin_peak_minutes <= 0:
        raise ValueError("response peak times must be positive")
    if parameters.post_meal_window_minutes <= 0:
        raise ValueError("the post-meal window must be positive")


@dataclass(frozen=True)
class FittedModel:
    """A fitted parameter set together with the settings that produced it.

    The parameters alone are not enough to re-solve anything.  Gains fitted
    with the reversion term off are not valid in a design that has it on:
    the reversion column is strong enough to absorb an entire post-meal
    excursion, so re-solving a stored fit under the wrong flag can drive the
    carbohydrate and insulin gains to zero and make a perfectly sound subject
    look unidentifiable.  The window selection matters for the same reason --
    different windows, different fit.

    Anything that rebuilds a design matrix should load this rather than
    :func:`load_optimized_parameters`, and pass ``use_reversion`` and
    ``selection`` through rather than relying on the defaults.
    """

    patient: int
    parameters: GlucoseResponseParameters
    selection: WindowSelection
    use_reversion: bool
    icr_prior_strength: float
    fit_status: str
    unidentified_parameters: tuple[str, ...]
    caveats: tuple[str, ...]
    gain_caveats: dict[str, str]
    holdout_test_skill: float | None
    in_sample_skill: float | None
    identifiability: dict[str, Any]

    @property
    def is_usable(self) -> bool:
        """Whether every fitted gain means what it appears to mean.

        False when any gain is undetermined, pinned at a bound, or held back
        from a sign reversal -- cases where the stored number is an artefact
        of the constraint rather than an estimate.
        """
        return self.fit_status == "success" and not self.caveats

    def gains_are_sound(self, *gains: str) -> bool:
        """Whether the named gains specifically carry no caveat.

        Use this rather than :attr:`is_usable` when a stage depends on only
        some of the gains: a pinned closed-loop gain or shape parameter is no
        reason to discard a subject whose carbohydrate and insulin
        sensitivities are sound.
        """
        return self.fit_status != "max_evaluations_reached" and not any(
            name in self.gain_caveats for name in gains
        )

    def generalises(self, threshold: float = 0.05) -> bool:
        """Whether held-out skill clears ``threshold``.

        Separate from :attr:`is_usable`: a fit can be perfectly identified and
        still describe held-out days barely better than a flat line.
        """
        return self.holdout_test_skill is not None and self.holdout_test_skill > threshold


def _read_record(parameters_dir: Path | str, patient: int) -> tuple[dict[str, Any], Path]:
    """Read, version-check and identity-check one subject's stored record."""
    path = optimized_parameters_path(parameters_dir, patient)
    if not path.is_file():
        raise FileNotFoundError(
            f"Optimized response parameters not found: {path}. "
            "Run fit_cbg_model_parameters.py first, or pass --use-default-parameters."
        )
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid optimized-parameters file: {path}") from error
    version = record.get("schema_version")
    if version != FIT_SCHEMA_VERSION:
        raise ValueError(
            f"{path} was written by schema version {version}, but this code expects "
            f"version {FIT_SCHEMA_VERSION}. The response model changed; re-run "
            "fit_cbg_model_parameters.py to regenerate it."
        )
    if record.get("patient") != patient:
        raise ValueError(
            f"Optimized-parameters file is for patient {record.get('patient')}, "
            f"not {patient}: {path}"
        )
    return record, path


def load_fit_record(parameters_dir: Path | str, patient: int) -> FittedModel:
    """Load a fitted parameter set *and* the configuration that produced it.

    Prefer this over :func:`load_optimized_parameters` whenever the fit will
    be re-solved, extended, or compared against a freshly built design.
    """
    record, path = _read_record(parameters_dir, patient)
    parameters = load_optimized_parameters(parameters_dir, patient)
    stored_selection = record.get("window_selection") or {}
    known = {field.name for field in fields(WindowSelection)}
    unexpected = set(stored_selection) - known
    if unexpected:
        raise ValueError(
            f"{path} records window-selection fields this code does not know "
            f"({', '.join(sorted(unexpected))}); re-run the fitter."
        )
    holdout = (record.get("holdout") or {}).get("test") or {}
    return FittedModel(
        patient=patient,
        parameters=parameters,
        selection=WindowSelection(**stored_selection),
        use_reversion=bool(record.get("use_reversion", False)),
        icr_prior_strength=float(record.get("icr_prior_strength", 0.0)),
        fit_status=str(record.get("fit_status", "unknown")),
        unidentified_parameters=tuple(record.get("unidentified_parameters") or ()),
        caveats=tuple(record.get("caveats") or ()),
        gain_caveats=dict(record.get("gain_caveats") or {}),
        holdout_test_skill=holdout.get("skill_vs_flat"),
        in_sample_skill=(record.get("metrics_after") or {}).get("skill_vs_flat"),
        identifiability=dict(record.get("identifiability") or {}),
    )


def load_optimized_parameters(
    parameters_dir: Path | str, patient: int
) -> GlucoseResponseParameters:
    """Load validated fitted parameters for ``patient`` from the JSON store.

    This returns the parameters only.  If you are going to rebuild a design
    matrix or re-solve gains, use :func:`load_fit_record` instead -- the
    reversion flag and window selection are part of what makes these numbers
    mean what they mean, and silently re-solving under different settings can
    zero out the gains.  See :class:`FittedModel`.
    """
    path = optimized_parameters_path(parameters_dir, patient)
    if not path.is_file():
        raise FileNotFoundError(
            f"Optimized response parameters not found: {path}. "
            "Run fit_cbg_model_parameters.py first, or pass --use-default-parameters."
        )
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        raw_parameters = record["parameters"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError(f"Invalid optimized-parameters file: {path}") from error
    version = record.get("schema_version")
    if version != FIT_SCHEMA_VERSION:
        raise ValueError(
            f"{path} was written by schema version {version}, but this code expects "
            f"version {FIT_SCHEMA_VERSION}. The response model changed; re-run "
            "fit_cbg_model_parameters.py to regenerate it."
        )
    if record.get("patient") != patient:
        raise ValueError(
            f"Optimized-parameters file is for patient {record.get('patient')}, "
            f"not {patient}: {path}"
        )
    allowed = {field.name for field in fields(GlucoseResponseParameters)}
    if set(raw_parameters) != allowed:
        raise ValueError(f"Optimized-parameters file has an unexpected parameter set: {path}")
    try:
        parameters = GlucoseResponseParameters(
            **{name: float(raw_parameters[name]) for name in allowed}
        )
        _validate_parameters(parameters)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Optimized-parameters file contains invalid values: {path}") from error
    return parameters
