"""Hour-of-day pump settings derived from the fitted CBG response model.

An insulin pump is tuned through three profiles, each one value per hour of
the day: the **basal rate** in units per hour, the **correction factor**, and
the **insulin-to-carbohydrate ratio** (ICR).  Together they determine a dose::

    insulin = max(A + B - IOB, 0)
    A = (glucose - target_glucose) * correction_factor
    B = carbs * ICR

:mod:`cbg_model_analysis` already separates a glucose trajectory into the part
the carbohydrate pushed up and the part the insulin pulled down, but it does
so with *one* sensitivity per subject.  This module turns that decomposition
into the three hourly profiles, which means estimating how the two
sensitivities vary across the day.

What is actually estimated, and what is not
-------------------------------------------
Insulin sensitivity genuinely varies with time of day -- the dawn phenomenon
is the best-known example -- so an hourly profile is the right object.  The
difficulty is that a single hour contains at most a few dozen meals across a
two-month record, while the carbohydrate and insulin gains are already only
weakly separable when pooled over every meal the subject ate.  Fitting 24
independent values per gain would produce noise with a diurnal shape.

Three choices follow from that, and they are the substance of this module:

* **A smooth periodic basis.**  Each gain becomes a low-order Fourier series
  in the clock hour *at which the dose was given*.  Because the model is
  linear in the gains, expanding one gain into ``2M+1`` basis coefficients
  just splits one design column into ``2M+1`` columns -- the model stays
  linear, and the closed-form solve of :mod:`cbg_parameter_fitting` carries
  over unchanged.  No outer search is added.

* **Shrinkage toward the subject's own flat fit.**  Every harmonic is
  penalised; the constant term is not.  As the penalty grows the profile
  flattens and the system reduces exactly to the pooled subject-level solve,
  so the flat fit is the limit point rather than a separate special case.

* **Refusal.**  The gains can and do come out non-physiological -- a negative
  carbohydrate sensitivity makes the ICR negative, and an insulin sensitivity
  collapsing toward zero makes ``1 / ISF`` explode.  Dividing by a weakly
  identified quantity is the central hazard here.  Rather than emit such a
  number, the solve walks up a ladder of penalty strengths and takes the
  first profile that is physiologically admissible at every hour; if none is,
  the subject is reported as a refusal with a reason.

Which parts are evidence and which are prior
--------------------------------------------
This distinction matters more than any other number in the output, so it is
carried through to the JSON as explicit provenance flags.

The fitter pins the *ratio* of the two gains with a prior built from the
subject's own meal boluses (``estimate_carb_ratio``), because the data alone
cannot pin it.  That prior is kept here, but it is applied **only to the
constant terms** of the two series.  So:

* the daily-average ICR is substantially a restatement of the subject's
  existing pump setting, not independent evidence, and is flagged
  ``prior_dominated``;
* the hour-of-day *shape* -- that a subject needs proportionally more insulin
  at 07:00 than at 22:00 -- is estimated from the data, because the prior
  does not act on the harmonics at all.

Read the shape; treat the level as a sanity check.

The basal profile is a different kind of quantity
-------------------------------------------------
Basal rate cannot be read off the meal/insulin gains: the model works in
changes relative to an anchor, and a steady background infusion is absorbed
into that anchor.  It is estimated instead from what the pump did during
*fasting segments* -- stretches with no carbohydrate and no user bolus -- plus
a model-based correction for whatever glucose drift the pump failed to cancel
during them::

    basal(h) = R(h) + clip(r(h) / ISF(h), +/- delta_max)

``R(h)`` is the median rate actually delivered in hour ``h`` during fasting,
and ``r(h)`` is the residual glucose trend in mg/dL per hour over the same
samples.  There is no flatness *filter*: flatness is the thing being
measured.  If glucose held steady, ``r`` is zero and no adjustment is made;
``r`` is exactly the extent to which current delivery failed to hold the line,
and ``r / ISF`` is the standard basal-test arithmetic for cancelling it.

**These subjects are on automated insulin delivery.**  The loop delivers
*because* glucose is high, so ``R(h)`` describes the controller's behaviour,
not an open-loop basal requirement.  What comes out is "what the loop settled
on when it had nothing else to fix, corrected for the drift it still failed to
cancel".  For someone who will remain on AID that is arguably the more useful
number, but it is not what a clinical basal test measures and must not be read
as though it were.

Scope
-----
These profiles are a retrospective description of one subject's recorded data.
They are not validated against any clinical outcome, were not compared against
a reference basal test or against clinician-set parameters, and derive from a
model whose two principal gains are weakly identified and partly set by a
prior.  **They must not be entered into an insulin pump and must not be used
to calculate a dose.**  Their purpose is to raise hypotheses a clinician can
test, and the per-hour uncertainty and coverage figures reported beside them
are part of the output, not an appendix to it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

try:  # Support both ``python AZTID/...`` and module use.
    from .cbg_model_analysis import (
        BOLUS,
        BOLUS_IS_AUTO,
        CARB_RESPONSE_ORDER,
        CARBS,
        FlatDesign,
        GLUCOSE,
        GlucoseResponseParameters,
        INSULIN_RESPONSE_ORDER,
        TIME,
        design_columns,
        response_fraction,
    )
    from .cbg_parameter_fitting import InsufficientMealDataError, PreparedFitData
    from .patient_data import BASAL_RATE_COLUMN, MAX_BASAL_INTERVAL_MINUTES
except ImportError:  # pragma: no cover - exercised when run as a file.
    from cbg_model_analysis import (
        BOLUS,
        BOLUS_IS_AUTO,
        CARB_RESPONSE_ORDER,
        CARBS,
        FlatDesign,
        GLUCOSE,
        GlucoseResponseParameters,
        INSULIN_RESPONSE_ORDER,
        TIME,
        design_columns,
        response_fraction,
    )
    from cbg_parameter_fitting import InsufficientMealDataError, PreparedFitData
    from patient_data import BASAL_RATE_COLUMN, MAX_BASAL_INTERVAL_MINUTES


PUMP_SETTINGS_SCHEMA_VERSION = 1
PUMP_SETTINGS_STORE_NAME = "Derived Pump Settings"

HOURS_PER_DAY = 24

# Fundamental (one cycle per day, the dawn-phenomenon direction) plus the
# first harmonic (morning/evening asymmetry).  Five coefficients per gain
# against a few dozen meals per hour; more harmonics are available but are
# not the default for a reason.
DEFAULT_HARMONICS = 2

# Penalty ladder, in units of "how hard is a harmonic penalised relative to
# one standard unit of the signal it explains".  The last rung is the flat
# profile itself, which is admissible whenever the subject-level fit was, so
# the ladder terminates in the pooled solve rather than in a failure.
LAMBDA_LADDER = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 256.0, np.inf)

# Physiological admissibility, checked at every hour.  Deliberately generous:
# these catch a fit that has gone somewhere absurd, they do not enforce a
# clinical opinion about any individual.
#
# The ISF window is calibrated on OPEN-LOOP expectations, and that is
# deliberate.  Across this cohort the fitted ISF runs 1.70 to 37.66 mg/dL/U
# with a median of 14.68, against the 2-3x larger values the rules of 500 and
# 1800 would imply, so a floor of 10 rejects a substantial fraction of
# subjects -- which is the intended behaviour, not an accident of
# calibration.
#
# Why the fitted gains sit low is NOT established by this analysis, and two
# explanations are at least equally plausible:
#
#   * Closed-loop attenuation.  The controller damps the same excursion the
#     user's bolus is being credited for, so part of the recovery is
#     attributed to the loop rather than to the bolus.
#   * Regression dilution.  Self-reported carbohydrate counts carry large
#     error, and classical errors-in-variables attenuates the coefficient on
#     a noisy regressor; the ICR prior then drags insulin_sensitivity down
#     together with carb_sensitivity.
#
# Nothing here distinguishes them, and neither should be repeated as settled.
#
# The guard does not depend on which is right, which is what makes it safe to
# apply without resolving the question.  Under either explanation the fitted
# gain is biased LOW relative to the open-loop sensitivity a pump inverts --
# how far one unit moves glucose with nothing else intervening.  Inverting a
# downward-biased ISF overstates the dose required, which is the dangerous
# direction: an ISF of 1.7 implies 53 units to correct a glucose of 200.
#
# So a low fitted ISF is not necessarily a bad *estimate* of what it
# measures.  It is still the wrong quantity to invert, and this guard exists
# to stop that inversion rather than to pass judgement on the fit.
ISF_BOUNDS_MG_DL_PER_UNIT = (10.0, 150.0)
CARB_RATIO_BOUNDS_G_PER_UNIT = (1.0, 40.0)
CARB_SENSITIVITY_FLOOR_MG_DL_PER_G = 0.2

# Ceiling on the highest-to-lowest ratio of an hourly profile.
#
# Measured circadian variation in insulin sensitivity is roughly 1.3- to
# 2-fold, the dawn phenomenon being the largest single contributor.  Fits
# here will happily produce more -- subject 6 reaches 4.3-fold -- and the
# held-out skill genuinely improves when they do, so this is not simple
# overfitting.  The likelier explanation is a confound this model cannot
# separate: the gain is indexed by the clock hour a dose was given, so
# anything that systematically differs between meals at different times of
# day is absorbed into it.  Breakfast is the meal whose carbohydrate content
# is most often underestimated, and an underestimated meal looks exactly like
# insulin failing to work -- a low apparent ISF at 07:00 -- whether the cause
# is physiology or arithmetic.
#
# Capping is the safe direction.  A profile that swings four-fold would, taken
# literally as a pump setting, mean a breakfast carbohydrate ratio four times
# the one used at midnight.  The uncapped amplitude is still reported as a
# diagnostic, so the finding is not lost -- only the setting is constrained.
MAX_PEAK_TO_TROUGH_RATIO = 2.5

# Box bounds for the linear solve.  Finite, because BVLS misbehaves with
# infinite bounds and because a pinned coefficient is a visible failure
# rather than a silent absurdity.  Harmonics are signed and so are bounded
# symmetrically; the constant terms inherit the fitter's own gain bounds.
CARB_MEAN_BOUNDS = (0.0, 30.0)
INSULIN_MEAN_BOUNDS = (0.0, 300.0)
HARMONIC_BOUND = 300.0
AUTO_GAIN_BOUNDS = (0.0, 300.0)
REVERSION_BOUNDS = (0.0, 1.0)

# --- Fasting-segment detection, for the basal profile ---------------------
#
# The fitter's "quiet" windows require roughly fourteen clear hours (a
# 600-minute action horizon plus a 240-minute window), so they exist almost
# only overnight: subjects have between 0 and 44 of them, and subject 1 has
# none.  That cannot give 24-hour coverage.  Four hours is the point at which
# essentially all of a meal's absorption and about 95% of a rapid analogue's
# action are complete under the fitted kernels, and it makes daytime hours
# reachable.  This is a deliberate relaxation relative to the fitting path.
DEFAULT_FASTING_LOOKBACK_MINUTES = 240.0
DEFAULT_FASTING_LOOKAHEAD_MINUTES = 60.0

# Span of the centred difference used to measure residual glucose drift.
DRIFT_HALF_SPAN_MINUTES = 30.0
DRIFT_MATCH_TOLERANCE_MINUTES = 7.5

# An hour needs at least this many fasting samples before a basal rate is
# reported for it.  Twelve five-minute samples is one hour of evidence,
# gathered across the whole record.
DEFAULT_MIN_FASTING_SAMPLES = 12

# A CGM artefact must not be able to produce an absurd recommendation.
DEFAULT_MAX_DRIFT_ADJUSTMENT_UNITS_PER_HOUR = 0.3

# Only used to document the dosing formula and to drive :func:`insulin_dose`.
# It is not a tuned parameter and nothing in the fit depends on it.
DEFAULT_TARGET_GLUCOSE_MG_DL = 110.0

# Held-out skill below which a subject-level fit counts as only marginally
# generalising.  Such a fit is not refused -- it does beat a flat line -- but
# an hour-of-day decomposition of a model that barely generalises rests on
# thinner evidence than its own numbers suggest, so it is flagged.  Subjects
# 12 (+0.008) and 22 (+0.014) sit here.
MARGINAL_HOLDOUT_SKILL = 0.05

# The two gains this stage re-solves and divides into.  Only these block;
# everything else in the fit degrades the result without invalidating it.
PRINCIPAL_GAINS = ("carb_sensitivity", "insulin_sensitivity")

# Fit states this code knows how to interpret.  Anything else is treated as
# a refusal rather than assumed benign, so a future fitter that invents a
# status cannot have it silently ignored here.
KNOWN_FIT_STATUSES = ("success", "partially_identified")

DISCLAIMER = (
    "Retrospective description of recorded data. Not validated against any "
    "clinical outcome, not compared against a reference basal test, and "
    "derived from a model whose carbohydrate and insulin gains are weakly "
    "identified and partly set by a prior. Must not be entered into an "
    "insulin pump and must not be used to calculate an insulin dose."
)


class PumpSettingsError(ValueError):
    """Raised when hourly settings cannot be derived for a subject."""


def _json_number(value: float) -> float | None:
    """A float safe to serialise, or ``None`` if it is not finite.

    ``json.dumps`` happily writes bare ``NaN`` and ``Infinity``, neither of
    which is valid JSON; a strict parser rejects the entire file rather than
    the one field.  Both arise naturally here -- the flat limit of the
    shrinkage ladder *is* infinity, and a degenerate fit gives a NaN relative
    profile -- so every number that can be non-finite goes through this on
    the way out.  The accompanying boolean flags
    (``collapsed_to_flat_profile``) carry the meaning that the infinity would
    otherwise have.
    """
    number = float(value)
    return number if np.isfinite(number) else None


# --------------------------------------------------------------------------
# The circadian basis
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CircadianBasis:
    """A periodic Fourier basis in the clock hour.

    Fourier rather than 24 free hourly values or a B-spline for three
    reasons: continuity across the 23:00 -> 00:00 boundary is automatic
    rather than an imposed constraint; ``2M+1`` coefficients is the right
    order of magnitude against the amount of data an individual hour holds;
    and shrinking a harmonic toward zero is *exactly* "pool toward the
    subject-level gain", which makes the penalty below a single row per
    coefficient.
    """

    harmonics: int = DEFAULT_HARMONICS

    def __post_init__(self) -> None:
        if self.harmonics < 0:
            raise ValueError("harmonics must not be negative")
        if self.harmonics >= HOURS_PER_DAY // 2:
            raise ValueError("harmonics must be well below the Nyquist limit of 12")

    @property
    def size(self) -> int:
        """Number of coefficients, ``2M + 1``."""
        return 2 * self.harmonics + 1

    def design(self, hours: np.ndarray | float) -> np.ndarray:
        """Basis matrix ``(n, 2M+1)`` evaluated at the given clock hours."""
        hour = np.atleast_1d(np.asarray(hours, dtype=float))
        columns = [np.ones_like(hour)]
        for order in range(1, self.harmonics + 1):
            angle = 2.0 * np.pi * order * hour / HOURS_PER_DAY
            columns.append(np.cos(angle))
            columns.append(np.sin(angle))
        return np.column_stack(columns)

    def evaluate(self, coefficients: np.ndarray, hours: np.ndarray | float) -> np.ndarray:
        """The series value at the given hours.

        The constant term is the *daily mean* of the series: every harmonic
        integrates to zero over a full day.  That is what lets the prior act
        on the level while leaving the shape free.
        """
        coefficients = np.asarray(coefficients, dtype=float)
        if coefficients.size != self.size:
            raise ValueError(
                f"expected {self.size} coefficients for {self.harmonics} harmonics, "
                f"got {coefficients.size}"
            )
        # Elementwise product and reduction rather than a matrix-vector
        # product, for the reason documented in
        # ``cbg_model_analysis.combine_columns``: numpy's BLAS matvec kernel
        # raises spurious RuntimeWarnings on well-conditioned inputs of this
        # shape, which would bury real warnings in noise.
        return (self.design(hours) * coefficients[None, :]).sum(axis=1)


def hour_centres() -> np.ndarray:
    """Mid-points of the 24 clock hours, where settings are reported."""
    return np.arange(HOURS_PER_DAY, dtype=float) + 0.5


def _admissibility_grid() -> np.ndarray:
    """Half-hourly grid on which a profile is checked for admissibility.

    Finer than the reporting grid on purpose: a Fourier series can dip
    between two hour centres, and a profile that is negative anywhere is not
    worth reporting at the points where it happens to be positive.
    """
    return np.arange(0.0, HOURS_PER_DAY, 0.5)


# --------------------------------------------------------------------------
# Hour-of-day design columns
# --------------------------------------------------------------------------


def dose_clock_hours(flat: FlatDesign, pairs: Any) -> np.ndarray:
    """Clock hour of each (observation, dose) pairing's *dose*.

    Pump settings are indexed by the time the dose was given, not by the time
    its effect was observed -- which is also the convenient choice, because
    it makes the hourly expansion a pure reweighting of the existing pair
    arrays rather than anything structural.

    ``ResponseWindow`` stores each dose as minutes *before* the anchor, so
    the dose time is ``anchor_time - at_anchor_minutes``.  Working in hours
    of the day avoids per-pair datetime arithmetic entirely.
    """
    if pairs.row.size == 0:
        return np.array([], dtype=float)
    anchor_hours = np.array(
        [
            window.anchor_time.hour
            + window.anchor_time.minute / 60.0
            + window.anchor_time.second / 3600.0
            for window in flat.windows
        ],
        dtype=float,
    )
    # Map a global observation row back to the window that produced it.
    window_of_row = np.searchsorted(flat.row_offsets, pairs.row, side="right") - 1
    hours = anchor_hours[window_of_row] - pairs.at_anchor_minutes / 60.0
    return np.mod(hours, HOURS_PER_DAY)


def circadian_columns(
    flat: FlatDesign,
    pairs: Any,
    basis: CircadianBasis,
    peak_minutes: float,
    order: int,
) -> np.ndarray:
    """Expand one input's design column into ``2M+1`` hour-of-day columns.

    Column ``k`` is the ordinary cumulative-effect column with each dose
    reweighted by basis function ``k`` evaluated at that dose's clock hour.
    Summing them with coefficients ``beta`` reproduces exactly what a gain
    varying as ``s(h) = sum_k beta_k phi_k(h)`` would give -- so the model
    remains linear in ``beta`` and the closed-form gain solve still applies.
    """
    n_rows = flat.n_rows
    if pairs.row.size == 0:
        return np.zeros((n_rows, basis.size), dtype=float)
    acted = response_fraction(
        pairs.elapsed_minutes + pairs.at_anchor_minutes, peak_minutes, order
    )
    acted_at_anchor = response_fraction(pairs.at_anchor_minutes, peak_minutes, order)
    effect = pairs.dose * (acted - acted_at_anchor)
    phi = basis.design(dose_clock_hours(flat, pairs))
    return np.column_stack(
        [
            np.bincount(pairs.row, weights=effect * phi[:, k], minlength=n_rows)
            for k in range(basis.size)
        ]
    )


def hourly_design(
    flat: FlatDesign,
    shape: np.ndarray,
    basis: CircadianBasis,
    use_reversion: bool = True,
) -> np.ndarray:
    """Full design matrix with hour-resolved carbohydrate and insulin gains.

    Layout, which the coefficient vector mirrors throughout this module::

        [0 .. K-1]      carbohydrate basis columns
        [K .. 2K-1]     user-insulin basis columns (negated)
        [2K]            closed-loop insulin (scalar)
        [2K+1]          reversion (scalar)

    where ``K = basis.size``.  The closed-loop and reversion terms stay
    scalar deliberately: they are nuisance terms rather than pump settings,
    and giving them 24-hour freedom would let them absorb the diurnal
    structure this is trying to measure.
    """
    food_peak, insulin_peak, _ = (float(value) for value in shape)
    carb = circadian_columns(flat, flat.carb, basis, food_peak, CARB_RESPONSE_ORDER)
    insulin = circadian_columns(
        flat, flat.user_insulin, basis, insulin_peak, INSULIN_RESPONSE_ORDER
    )
    scalar = design_columns(flat, shape, use_reversion)
    return np.column_stack([carb, -insulin, scalar[:, 2], scalar[:, 3]])


def coefficient_bounds(basis: CircadianBasis) -> tuple[np.ndarray, np.ndarray]:
    """Box bounds matching the layout of :func:`hourly_design`."""
    size = basis.size
    lower = np.empty(2 * size + 2, dtype=float)
    upper = np.empty(2 * size + 2, dtype=float)
    lower[0], upper[0] = CARB_MEAN_BOUNDS
    lower[1:size], upper[1:size] = -HARMONIC_BOUND, HARMONIC_BOUND
    lower[size], upper[size] = INSULIN_MEAN_BOUNDS
    lower[size + 1 : 2 * size] = -HARMONIC_BOUND
    upper[size + 1 : 2 * size] = HARMONIC_BOUND
    lower[2 * size], upper[2 * size] = AUTO_GAIN_BOUNDS
    lower[2 * size + 1], upper[2 * size + 1] = REVERSION_BOUNDS
    return lower, upper


# --------------------------------------------------------------------------
# The penalised solve
# --------------------------------------------------------------------------


def _harmonic_penalty_rows(
    columns: np.ndarray, weights: np.ndarray, basis: CircadianBasis, strength: float
) -> tuple[np.ndarray, np.ndarray]:
    """Shrinkage rows pulling every harmonic toward zero.

    Row ``k`` reads ``strength * ||X_k||_w * beta_k = 0``.  Scaling by the
    weighted column norm is what makes ``strength`` dimensionless and
    invariant to the units of the dose: it penalises each harmonic in
    proportion to the signal that harmonic is able to explain, so
    ``strength = 1`` means "worth about one standard unit of that signal".

    The constant terms -- coefficients ``0`` and ``K`` -- are never
    penalised, so the limit as ``strength -> infinity`` is precisely the flat,
    pooled subject-level solve.  That is why this is pooling and not merely
    ridge regression.
    """
    size = basis.size
    n_coefficients = 2 * size + 2
    scaled = columns * weights[:, None]
    norms = np.linalg.norm(scaled, axis=0)
    harmonic_indices = [k for k in range(1, size)] + [
        size + k for k in range(1, size)
    ]
    rows = np.zeros((len(harmonic_indices), n_coefficients), dtype=float)
    for position, index in enumerate(harmonic_indices):
        # A column that carries no signal gets no penalty scale of its own;
        # fall back to the mean norm so the coefficient is still pinned
        # rather than left free to take any value at no cost.
        scale = norms[index] if norms[index] > 0 else float(np.mean(norms))
        rows[position, index] = strength * scale
    return rows, np.zeros(len(harmonic_indices), dtype=float)


def _icr_prior_row(
    prepared: PreparedFitData, basis: CircadianBasis, strength: float
) -> tuple[np.ndarray, float] | None:
    """The rules-of-500-and-1800 row, acting on the constant terms only.

    This is ``cbg_parameter_fitting._prior_row`` rewritten for the expanded
    coefficient layout: ``carb_mean - insulin_mean / ICR_observed = 0``,
    scaled identically so that ``strength`` keeps the same meaning ("how many
    windows is this belief worth").

    Restricting it to indices ``0`` and ``K`` is the whole point.  The prior
    reads the subject's existing carbohydrate ratio off their own meal
    boluses, so letting it touch the harmonics would mean the hour-of-day
    shape was partly a restatement of the pump's current settings.  Confined
    to the constant terms, it pins the daily *level* -- which the data cannot
    pin anyway -- and leaves the *shape* to the data.
    """
    if strength <= 0 or not prepared.observed_carb_ratio:
        return None
    size = basis.size
    scale = strength * np.sqrt(prepared.n_windows) * prepared.median_carb_grams
    row = np.zeros(2 * size + 2, dtype=float)
    row[0] = scale
    row[size] = -scale / prepared.observed_carb_ratio
    return row, 0.0


def solve_hourly_coefficients(
    prepared: PreparedFitData,
    shape: np.ndarray,
    basis: CircadianBasis,
    shrinkage: float,
    icr_prior_strength: float = 8.0,
    use_reversion: bool = True,
) -> np.ndarray:
    """Penalised closed-form solve for the hour-resolved coefficients.

    Exactly the structure of ``cbg_parameter_fitting.solve_gains`` -- a
    bounded linear least squares with extra rows appended -- over ``2K+2``
    unknowns instead of four.  Because the hourly expansion kept the model
    linear, nothing iterative is needed here either; the shape parameters are
    taken from the subject-level fit and held fixed, so the whole hourly
    stage is one linear solve per rung of the ladder.

    ``shrinkage = inf`` is handled exactly rather than numerically: the
    harmonics are dropped from the system entirely and the surviving
    coefficients reproduce the flat subject-level fit.
    """
    columns = hourly_design(prepared.flat, shape, basis, use_reversion)
    weights = prepared.flat.weights
    target = prepared.flat.observed_glucose - prepared.flat.baseline_glucose

    size = basis.size
    n_coefficients = 2 * size + 2
    # The coefficients that survive the flat limit: the two constant terms
    # and the two scalar nuisance gains.
    constant_indices = np.array([0, size, 2 * size, 2 * size + 1])

    if not np.isfinite(shrinkage):
        # The flat limit.  Solving the reduced system directly avoids
        # inverting a matrix whose penalty rows have blown up, which would
        # be numerically pointless and could report a spurious condition.
        reduced = columns[:, constant_indices]
        matrix = reduced * weights[:, None]
        vector = target * weights
        prior = _icr_prior_row(prepared, basis, icr_prior_strength)
        if prior is not None:
            row, value = prior
            matrix = np.vstack([matrix, row[constant_indices]])
            vector = np.append(vector, value)
        lower, upper = coefficient_bounds(basis)
        reduced_solution = _bounded_lstsq(
            matrix, vector, lower[constant_indices], upper[constant_indices]
        )
        coefficients = np.zeros(n_coefficients, dtype=float)
        coefficients[constant_indices] = reduced_solution
        return coefficients

    matrix = columns * weights[:, None]
    vector = target * weights

    penalty_rows, penalty_values = _harmonic_penalty_rows(
        columns, weights, basis, shrinkage
    )
    matrix = np.vstack([matrix, penalty_rows])
    vector = np.concatenate([vector, penalty_values])

    prior = _icr_prior_row(prepared, basis, icr_prior_strength)
    if prior is not None:
        row, value = prior
        matrix = np.vstack([matrix, row])
        vector = np.append(vector, value)

    lower, upper = coefficient_bounds(basis)
    return _bounded_lstsq(matrix, vector, lower, upper)


def _bounded_lstsq(
    matrix: np.ndarray, vector: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> np.ndarray:
    """Least squares, falling back to a bounded solver only when needed.

    The same economy ``solve_gains`` makes: the unconstrained solution almost
    always satisfies the box already, and the bounded solver is an order of
    magnitude slower, so it is only paid for when a coefficient genuinely
    wants to leave its range.
    """
    solution, *_ = np.linalg.lstsq(matrix, vector, rcond=None)
    if (
        np.all(np.isfinite(solution))
        and np.all(solution >= lower)
        and np.all(solution <= upper)
    ):
        return solution

    from scipy.optimize import lsq_linear

    return lsq_linear(matrix, vector, bounds=(lower, upper), method="bvls").x


# --------------------------------------------------------------------------
# Admissibility and the ladder
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class HourlyGains:
    """Hour-resolved carbohydrate and insulin sensitivities for one subject."""

    basis: CircadianBasis
    coefficients: np.ndarray
    shrinkage: float
    shape: np.ndarray
    icr_prior_strength: float

    @property
    def carb_coefficients(self) -> np.ndarray:
        return self.coefficients[: self.basis.size]

    @property
    def insulin_coefficients(self) -> np.ndarray:
        return self.coefficients[self.basis.size : 2 * self.basis.size]

    @property
    def auto_insulin_gain(self) -> float:
        return float(self.coefficients[2 * self.basis.size])

    @property
    def reversion_gain(self) -> float:
        return float(self.coefficients[2 * self.basis.size + 1])

    def carb_sensitivity(self, hours: np.ndarray | float) -> np.ndarray:
        """Total rise in mg/dL per gram, for carbohydrate eaten at ``hours``."""
        return self.basis.evaluate(self.carb_coefficients, hours)

    def insulin_sensitivity(self, hours: np.ndarray | float) -> np.ndarray:
        """Total fall in mg/dL per unit, for insulin given at ``hours``.  ISF."""
        return self.basis.evaluate(self.insulin_coefficients, hours)

    @property
    def mean_carb_sensitivity(self) -> float:
        """Daily mean: the constant term, since harmonics integrate to zero."""
        return float(self.carb_coefficients[0])

    @property
    def mean_insulin_sensitivity(self) -> float:
        return float(self.insulin_coefficients[0])

    def relative_insulin_profile(self, hours: np.ndarray | float) -> np.ndarray:
        """ISF at each hour divided by its daily mean.

        The part of the output that is genuinely estimated from the data: the
        prior acts only on the mean, so dividing it out leaves the shape.
        """
        mean = self.mean_insulin_sensitivity
        if mean <= 0:
            return np.full_like(np.atleast_1d(np.asarray(hours, dtype=float)), np.nan)
        return self.insulin_sensitivity(hours) / mean


def peak_to_trough(gains: HourlyGains) -> dict[str, float]:
    """Highest-to-lowest ratio of each hourly profile, as a diagnostic."""
    grid = _admissibility_grid()
    result: dict[str, float] = {}
    for name, values in (
        ("insulin", gains.insulin_sensitivity(grid)),
        ("carb", gains.carb_sensitivity(grid)),
    ):
        low = float(np.min(values))
        result[name] = float(np.max(values) / low) if low > 0 else float("inf")
    return result


def shape_admissibility(
    gains: HourlyGains, max_peak_to_trough: float = MAX_PEAK_TO_TROUGH_RATIO
) -> list[str]:
    """Reasons the profile's *shape* is inadmissible; empty if it is fine.

    This is what the shrinkage ladder is driven by, and it deliberately tests
    only properties a hour-of-day profile must have to be meaningful at all:
    both sensitivities strictly positive at every hour, and a carbohydrate
    ratio that stays inside a plausible range across the day.  A profile that
    swings negative somewhere is an overfitted harmonic, and more shrinkage
    is the right answer to it.

    Whether the *level* is physiologically credible is a separate question
    with a separate remedy -- see :func:`isf_level_credible`.  Conflating the
    two would make the ladder shrink away real diurnal structure in response
    to a problem that shrinking cannot fix.

    Checked on a half-hourly grid rather than at the 24 reporting points,
    because a Fourier series is free to dip in between them.
    """
    grid = _admissibility_grid()
    carb = gains.carb_sensitivity(grid)
    insulin = gains.insulin_sensitivity(grid)
    problems: list[str] = []

    if not np.all(np.isfinite(carb)) or not np.all(np.isfinite(insulin)):
        return ["non-finite sensitivity"]

    if np.any(carb < CARB_SENSITIVITY_FLOOR_MG_DL_PER_G):
        problems.append(
            "carbohydrate sensitivity falls below "
            f"{CARB_SENSITIVITY_FLOOR_MG_DL_PER_G:g} mg/dL/g at "
            f"{int(np.sum(carb < CARB_SENSITIVITY_FLOOR_MG_DL_PER_G))} of "
            f"{grid.size} half-hours, which would make the ICR negative or "
            "unboundedly large"
        )
    if np.any(insulin <= 0):
        problems.append(
            "insulin sensitivity is non-positive at "
            f"{int(np.sum(insulin <= 0))} of {grid.size} half-hours"
        )

    if not problems:
        ratio = insulin / carb
        ratio_low, ratio_high = CARB_RATIO_BOUNDS_G_PER_UNIT
        if np.any(ratio < ratio_low) or np.any(ratio > ratio_high):
            problems.append(
                f"carbohydrate ratio leaves [{ratio_low:g}, {ratio_high:g}] g/U "
                f"(range {np.min(ratio):.1f} to {np.max(ratio):.1f})"
            )

    if not problems and np.isfinite(max_peak_to_trough):
        swings = peak_to_trough(gains)
        for name, swing in swings.items():
            if swing > max_peak_to_trough:
                problems.append(
                    f"{name} sensitivity swings {swing:.2f}-fold across the day, "
                    f"beyond the {max_peak_to_trough:g}-fold ceiling; measured "
                    "circadian variation is roughly 1.3- to 2-fold, and an "
                    "excess is more likely to be a time-of-day confound (such "
                    "as systematically mis-estimated breakfast carbohydrate) "
                    "than physiology"
                )
    return problems


def isf_level_credible(gains: HourlyGains) -> str | None:
    """Reason the ISF *level* is not physiologically credible, else ``None``.

    Separate from the shape test because it has a different remedy: no amount
    of shrinkage rescues a subject whose pooled insulin sensitivity came out
    at 1.7 mg/dL/U, and pretending otherwise would be worse than saying so.

    This gate is why the correction factor is the setting most often
    withheld.  It is the reciprocal of ISF, so the failure mode is
    asymmetric and dangerous: an ISF of 1.7 implies a correction factor of
    0.59 U per mg/dL, which would call for roughly 53 units to bring a
    glucose of 200 down to target.  The carbohydrate ratio survives the same
    fit because it is a *ratio* of the two gains -- when both collapse
    together, as they do along the collinear ridge, the ratio is far better
    determined than either gain alone.

    A withheld correction factor is not necessarily a verdict that the fit
    was poor.  A low ISF may be an accurate measurement of a downward-biased
    quantity -- whether from closed-loop attenuation or from regression
    dilution by carbohydrate-count error, which this analysis does not
    distinguish -- and simply not the open-loop quantity a pump inverts.  See
    the note on :data:`ISF_BOUNDS_MG_DL_PER_UNIT`.
    """
    low, high = ISF_BOUNDS_MG_DL_PER_UNIT
    grid = _admissibility_grid()
    insulin = gains.insulin_sensitivity(grid)
    if not np.all(np.isfinite(insulin)):
        return "insulin sensitivity is not finite"
    if np.min(insulin) < low or np.max(insulin) > high:
        return (
            f"fitted insulin sensitivity ({np.min(insulin):.1f} to "
            f"{np.max(insulin):.1f} mg/dL/U) leaves the plausible range "
            f"[{low:g}, {high:g}]; its reciprocal is the correction factor, so "
            "emitting one here would be unsafe. This is the signature of the "
            "carbohydrate/insulin collinearity collapsing both gains together, "
            "which leaves their ratio usable but neither gain usable alone."
        )
    return None


def fit_record_gate(
    record: dict[str, Any], min_holdout_skill: float = 0.0
) -> list[str]:
    """Subject-level reasons not to derive hourly settings at all.

    Three disqualifications, all read off the fitting record rather than
    re-derived here:

    * either *principal gain* was named unidentified or pinned to a bound --
      subject 23 has no carbohydrate entries at all, so its carbohydrate
      sensitivity is 0.00 by vacuity rather than by measurement, and an ICR
      built on it would be fabricated rather than merely noisy;
    * the fit ended in a state this code does not recognise;
    * the fitted parameters do not beat a flat line on held-out days, which
      means the subject-level model does not generalise and hour-of-day
      structure *within* it cannot be meaningful.

    Only ``carb_sensitivity`` and ``insulin_sensitivity`` block, because they
    are the only two quantities this stage re-solves and divides into.  A
    bound hit on a shape or on the closed-loop gain degrades the fit without
    invalidating those two, so it is reported as a caveat by
    :func:`fit_record_caveats` rather than refused.  That distinction is
    worth the extra function: blanket-refusing anything not marked a clean
    success discards subjects 10 and 15, whose principal gains are sound
    (ISF 20.37 and 14.10) and which between them have the best basal
    coverage in the cohort, over bounds hits on ``food_peak_minutes`` and
    ``insulin_sensitivity_auto``.

    The bounds check is not redundant with the unidentified list, and subject
    23 is why.  Its record names only ``carb_sensitivity`` as unidentified,
    but ``insulin_sensitivity`` is *also* zero, pinned at its lower bound,
    with the entire insulin effect absorbed by the closed-loop term.  A gain
    sitting on a bound is a fit that wanted to leave the physiological range
    and was stopped, which is a silent failure rather than a measurement --
    and a zero ISF is the one value it is least safe to carry forward, since
    everything downstream divides into it.
    """
    reasons: list[str] = []
    status = record.get("fit_status")
    if status not in KNOWN_FIT_STATUSES:
        reasons.append(
            f"subject-level fit status is {status!r}, which this code does "
            "not recognise"
        )
    unidentified = set(record.get("unidentified_parameters") or [])
    blocking = unidentified.intersection(PRINCIPAL_GAINS)
    if blocking:
        reasons.append(
            "the subject-level fit reports a gain this stage depends on as "
            "unidentified: " + ", ".join(sorted(blocking))
        )

    # ``gain_caveats`` is the fitter's own per-gain account of what went
    # wrong, and is preferred over inferring it from ``parameters_at_bounds``
    # because it says *why*.  For subject 23 it reports that the
    # unconstrained insulin sensitivity was -5.77 before clipping -- a
    # negative sensitivity, meaning insulin appeared to raise glucose -- which
    # is a far stronger signal than the bare fact that the gain sits on a
    # bound, and is not recoverable from the clipped value of 0.0 alone.
    gain_caveats = record.get("gain_caveats") or {}
    flagged = set(gain_caveats).intersection(PRINCIPAL_GAINS)
    for gain in sorted(flagged.difference(blocking)):
        reasons.append(
            f"the subject-level fit flags a gain this stage depends on: "
            f"{gain}: {gain_caveats[gain]}"
        )

    at_bounds = set(
        (record.get("identifiability") or {}).get("parameters_at_bounds") or []
    )
    pinned = at_bounds.intersection(PRINCIPAL_GAINS).difference(blocking | flagged)
    if pinned:
        reasons.append(
            "the subject-level fit pinned a gain this stage depends on to a "
            "bound rather than measuring it: " + ", ".join(sorted(pinned))
        )
    holdout = (record.get("holdout") or {}).get("test") or {}
    skill = holdout.get("skill_vs_flat")
    if skill is not None and skill < min_holdout_skill:
        reasons.append(
            f"held-out skill against a flat line is {skill:.3f}, below the "
            f"required {min_holdout_skill:.3f}: the subject-level model does "
            "not generalise, so an hour-of-day refinement of it would not either"
        )
    return reasons


def fit_record_caveats(record: dict[str, Any]) -> list[str]:
    """Problems with the underlying fit that weaken it without disqualifying it.

    These are the things :func:`fit_record_gate` deliberately lets through:
    a fit marked partially identified whose principal gains are nonetheless
    sound, and bounds hits on shapes or on the closed-loop gain.  They belong
    in the output because the hourly numbers carry no trace of them -- a
    profile derived from a fit whose carbohydrate kernel was pinned at its
    shortest allowed peak time looks exactly like one that was not.

    The fitter's own ``gain_caveats`` are quoted verbatim where it supplies
    them, rather than re-derived.  It knows why a gain is suspect and this
    module only knows that it is, so paraphrasing would lose the reason.
    """
    caveats: list[str] = []
    status = record.get("fit_status")
    unidentified = set(record.get("unidentified_parameters") or [])

    gain_caveats = record.get("gain_caveats") or {}
    covered = set()
    for gain in sorted(set(gain_caveats).difference(PRINCIPAL_GAINS)):
        caveats.append(f"{gain}: {gain_caveats[gain]}")
        covered.add(gain)

    if status == "partially_identified" and not covered:
        named = sorted(unidentified.difference(PRINCIPAL_GAINS))
        caveats.append(
            "the subject-level fit is marked partially identified"
            + (f" ({', '.join(named)})" if named else " without naming a parameter")
            + "; the gains this stage depends on were still measured"
        )

    other_unidentified = sorted(
        unidentified.difference(PRINCIPAL_GAINS).difference(covered)
    )
    if other_unidentified and status != "partially_identified":
        caveats.append(
            "unidentified in the subject-level fit, though not used directly "
            "here: " + ", ".join(other_unidentified)
        )

    at_bounds = set(
        (record.get("identifiability") or {}).get("parameters_at_bounds") or []
    )
    other_pinned = sorted(at_bounds.difference(PRINCIPAL_GAINS).difference(covered))
    if other_pinned:
        caveats.append(
            "pinned to a bound in the subject-level fit: "
            + ", ".join(other_pinned)
            + ". The shapes are held fixed here, so a pinned shape propagates "
            "into every hour of the profile."
        )
    return caveats


def evaluate_hourly_gains(
    prepared: PreparedFitData, gains: HourlyGains, use_reversion: bool = True
) -> dict[str, float]:
    """Unweighted error of an hourly fit, against the flat-line baseline.

    The same accounting ``cbg_parameter_fitting.evaluate_parameters`` uses,
    so hourly and subject-level numbers are directly comparable.
    """
    columns = hourly_design(prepared.flat, gains.shape, gains.basis, use_reversion)
    # Elementwise product and reduction rather than a matrix-vector product,
    # for the reason given in ``cbg_model_analysis.combine_columns``.
    predicted = prepared.flat.baseline_glucose + (
        columns * gains.coefficients[None, :]
    ).sum(axis=1)
    observed = prepared.flat.observed_glucose
    error = predicted - observed
    flat_error = prepared.flat.baseline_glucose - observed
    rmse = float(np.sqrt(np.mean(np.square(error))))
    rmse_flat = float(np.sqrt(np.mean(np.square(flat_error))))
    return {
        "n": int(error.size),
        "rmse": rmse,
        "rmse_flat": rmse_flat,
        "skill_vs_flat": float(1.0 - rmse / rmse_flat) if rmse_flat > 0 else float("nan"),
    }


def _gains_at(
    prepared: PreparedFitData,
    parameters: GlucoseResponseParameters,
    basis: CircadianBasis,
    shrinkage: float,
    icr_prior_strength: float,
    use_reversion: bool,
) -> HourlyGains:
    """Solve at one rung and wrap the coefficients."""
    coefficients = solve_hourly_coefficients(
        prepared,
        parameters.shape_vector,
        basis,
        shrinkage,
        icr_prior_strength=icr_prior_strength,
        use_reversion=use_reversion,
    )
    return HourlyGains(
        basis=basis,
        coefficients=coefficients,
        shrinkage=float(shrinkage),
        shape=np.asarray(parameters.shape_vector, dtype=float),
        icr_prior_strength=icr_prior_strength,
    )


def fit_hourly_gains(
    prepared: PreparedFitData,
    parameters: GlucoseResponseParameters,
    basis: CircadianBasis | None = None,
    icr_prior_strength: float = 8.0,
    use_reversion: bool = True,
    ladder: tuple[float, ...] = LAMBDA_LADDER,
    holdout_every: int = 4,
) -> tuple[HourlyGains, dict[str, Any]]:
    """Fit hour-resolved gains, choosing the shrinkage by held-out skill.

    How much diurnal structure to keep is the central question of this
    module, and it cannot be answered in-sample: more harmonics always fit
    the training residuals better, so an in-sample rule would hand back
    whatever amplitude the ladder's softest rung allowed.  Nor can it be
    answered by admissibility alone -- a profile can be positive everywhere,
    smooth, and still be a four-fold swing in insulin sensitivity that the
    physiology does not support and the next fortnight of data would not
    reproduce.

    So each rung is fitted on a subset of days and scored on the days held
    out, exactly as :func:`cbg_parameter_fitting.split_by_day` arranges for
    the subject-level fit -- by calendar day, because consecutive windows
    overlap and a random split would leak near-identical observations across
    the boundary.  The rung with the best held-out skill wins, among those
    whose profile is admissible, and the winner is then refitted on all days.

    **The flat profile is always a candidate.**  If no amount of hour-of-day
    structure predicts held-out days better than a single pooled gain, that
    is the answer, and the result says so in
    ``collapsed_to_flat_profile``.  "This subject's data do not support a
    time-varying setting" is a finding, not a failure, and it is the honest
    output whenever the diurnal signal is weaker than the noise.

    Falls back to pure admissibility selection when there are too few days to
    hold any out.  Raises :class:`PumpSettingsError` if even the flat limit
    is inadmissible -- the case where the subject's own pooled fit is already
    unusable, which is a refusal rather than something to paper over.

    Note what this does *not* do: it does not shrink in response to an
    implausible ISF *level*, because shrinking cannot fix one.  That is
    handled downstream by withholding the correction factor.
    """
    if basis is None:
        basis = CircadianBasis()

    try:
        from .cbg_parameter_fitting import split_by_day
    except ImportError:  # pragma: no cover - exercised when run as a file.
        from cbg_parameter_fitting import split_by_day

    try:
        train, test = split_by_day(prepared, holdout_every=holdout_every)
        validated = True
    except (InsufficientMealDataError, ValueError):
        train, test, validated = prepared, None, False

    attempts: list[dict[str, Any]] = []
    best: tuple[float, float] | None = None  # (skill, shrinkage)

    for shrinkage in ladder:
        candidate = _gains_at(
            train, parameters, basis, shrinkage, icr_prior_strength, use_reversion
        )
        problems = shape_admissibility(candidate)
        swings = peak_to_trough(candidate)
        attempt: dict[str, Any] = {
            # ``None`` marks the flat limit, whose shrinkage is infinite.
            "shrinkage": _json_number(shrinkage),
            "is_flat_limit": not np.isfinite(shrinkage),
            "admissible": not problems,
            "problems": problems,
            # Recorded at every rung, admissible or not, so the amplitude the
            # data wanted is visible even where the cap refused it.
            "insulin_peak_to_trough": (
                round(swings["insulin"], 3)
                if np.isfinite(swings["insulin"])
                else None
            ),
        }
        if not problems and validated and test is not None:
            scored = evaluate_hourly_gains(test, candidate, use_reversion)
            attempt["holdout_skill_vs_flat"] = round(scored["skill_vs_flat"], 5)
            attempt["holdout_rmse"] = round(scored["rmse"], 4)
            if np.isfinite(scored["skill_vs_flat"]) and (
                best is None or scored["skill_vs_flat"] > best[0]
            ):
                best = (scored["skill_vs_flat"], float(shrinkage))
        attempts.append(attempt)

    admissible = [a for a in attempts if a["admissible"]]
    if not admissible:
        raise PumpSettingsError(
            "No admissible hour-of-day profile exists for this subject, "
            "including the flat limit; the pooled fit itself is outside "
            "physiological range. Last problems: "
            + "; ".join(attempts[-1]["problems"])
        )

    if best is not None:
        chosen = best[1]
        selection = "held-out skill"
    else:
        # Not enough days to validate: fall back to the most structure that
        # is admissible, which is the softest admissible rung.
        chosen = admissible[0]["shrinkage"]
        selection = "first admissible rung (too few days to hold any out)"

    gains = _gains_at(
        prepared, parameters, basis, chosen, icr_prior_strength, use_reversion
    )
    # Refitting on all days can, in principle, move a profile that was
    # admissible on the training subset outside the range.  Walk up from the
    # chosen rung until the full-data profile is admissible too.
    while shape_admissibility(gains):
        harder = [s for s in ladder if s > chosen]
        if not harder:
            raise PumpSettingsError(
                "No admissible hour-of-day profile exists on the full record "
                "for this subject. Problems: "
                + "; ".join(shape_admissibility(gains))
            )
        chosen = harder[0]
        gains = _gains_at(
            prepared, parameters, basis, chosen, icr_prior_strength, use_reversion
        )

    unconstrained = [
        a["insulin_peak_to_trough"]
        for a in attempts
        if a["insulin_peak_to_trough"] is not None
    ]
    diagnostics = {
        # ``None`` when the flat limit won; the boolean beside it carries
        # that meaning without emitting a non-finite number.
        "shrinkage_accepted": _json_number(chosen),
        "shrinkage_is_flat_limit": not np.isfinite(chosen),
        "shrinkage_selected_by": selection,
        # What the unpenalised end of the ladder wanted, before the
        # physiological amplitude cap. A large gap between this and the
        # accepted profile's swing means the cap, not the data, is setting
        # the amplitude -- which is worth knowing when reading the shape.
        "largest_insulin_peak_to_trough_on_ladder": (
            round(max(unconstrained), 3) if unconstrained else None
        ),
        "amplitude_cap": MAX_PEAK_TO_TROUGH_RATIO,
        "validated_on_held_out_days": validated,
        "holdout_every_n_days": holdout_every if validated else None,
        "ladder": attempts,
        "harmonics": basis.harmonics,
        "in_sample": {
            key: round(value, 5) if isinstance(value, float) else value
            for key, value in evaluate_hourly_gains(
                prepared, gains, use_reversion
            ).items()
        },
    }
    return gains, diagnostics


# --------------------------------------------------------------------------
# Fasting segments and the basal profile
# --------------------------------------------------------------------------


def _event_times(data: pd.DataFrame, column: str, mask: np.ndarray | None = None) -> np.ndarray:
    """Sorted timestamps of positive entries in ``column``."""
    if column not in data.columns:
        return np.array([], dtype="datetime64[ns]")
    values = pd.to_numeric(data[column], errors="coerce").to_numpy(dtype=float)
    keep = np.isfinite(values) & (values > 0)
    if mask is not None:
        keep &= mask
    times = data[TIME].to_numpy(dtype="datetime64[ns]")[keep]
    return np.sort(times)


def fasting_sample_mask(
    data: pd.DataFrame,
    lookback_minutes: float = DEFAULT_FASTING_LOOKBACK_MINUTES,
    lookahead_minutes: float = DEFAULT_FASTING_LOOKAHEAD_MINUTES,
) -> np.ndarray:
    """Samples with no carbohydrate and no user bolus anywhere nearby.

    The lookback has to cover the tail of a meal and of its bolus; the
    (shorter) lookahead keeps a sample from being credited to the background
    when a meal was about to be eaten and the subject had already pre-bolused.

    Automatic boluses and closed-loop basal are deliberately *not*
    disqualifying.  They are precisely what is being measured: the question
    is what the loop delivers when there is nothing else going on.
    """
    if TIME not in data.columns:
        raise ValueError(f"data is missing the {TIME!r} column")
    times = data[TIME].to_numpy(dtype="datetime64[ns]")
    if times.size == 0:
        return np.zeros(0, dtype=bool)

    is_auto = (
        data[BOLUS_IS_AUTO].fillna(False).to_numpy(dtype=bool)
        if BOLUS_IS_AUTO in data.columns
        else np.zeros(len(data), dtype=bool)
    )
    disqualifying = np.sort(
        np.concatenate(
            [
                _event_times(data, CARBS),
                _event_times(data, BOLUS, mask=~is_auto),
            ]
        )
    )
    if disqualifying.size == 0:
        return np.ones(times.size, dtype=bool)

    back = np.timedelta64(int(lookback_minutes * 60), "s")
    ahead = np.timedelta64(int(lookahead_minutes * 60), "s")
    first = np.searchsorted(disqualifying, times - back, side="left")
    last = np.searchsorted(disqualifying, times + ahead, side="right")
    return last <= first


def _nearest_index(
    times: np.ndarray, targets: np.ndarray, tolerance_minutes: float
) -> np.ndarray:
    """Index of the sample nearest each target time, or -1 if none is close.

    Needed because the record is nominally five-minutely but has dropouts; a
    drift measured across a gap would be a slope through missing data.
    """
    if times.size == 0:
        return np.full(targets.shape, -1, dtype=int)
    right = np.searchsorted(times, targets, side="left")
    left = np.clip(right - 1, 0, times.size - 1)
    right = np.clip(right, 0, times.size - 1)
    gap_left = np.abs((times[left] - targets).astype("timedelta64[s]").astype(float))
    gap_right = np.abs((times[right] - targets).astype("timedelta64[s]").astype(float))
    nearest = np.where(gap_left <= gap_right, left, right)
    gap = np.minimum(gap_left, gap_right) / 60.0
    return np.where(gap <= tolerance_minutes, nearest, -1)


def fasting_glucose_drift(
    data: pd.DataFrame,
    fasting: np.ndarray,
    half_span_minutes: float = DRIFT_HALF_SPAN_MINUTES,
) -> np.ndarray:
    """Residual glucose trend at each sample, mg/dL per hour, else NaN.

    A centred difference across ``2 * half_span`` minutes.  Both endpoints
    must themselves be fasting samples and must fall close to their target
    times, so a slope is never measured across a meal boundary or a dropout.

    This is the quantity the basal correction acts on.  It is not a filter:
    a flat stretch simply gives zero and no adjustment.
    """
    times = data[TIME].to_numpy(dtype="datetime64[ns]")
    glucose = pd.to_numeric(data[GLUCOSE], errors="coerce").to_numpy(dtype=float)
    span = np.timedelta64(int(half_span_minutes * 60), "s")

    before = _nearest_index(times, times - span, DRIFT_MATCH_TOLERANCE_MINUTES)
    after = _nearest_index(times, times + span, DRIFT_MATCH_TOLERANCE_MINUTES)

    drift = np.full(times.size, np.nan, dtype=float)
    usable = (
        fasting
        & (before >= 0)
        & (after >= 0)
        & fasting[np.clip(before, 0, None)]
        & fasting[np.clip(after, 0, None)]
    )
    if not np.any(usable):
        return drift
    index = np.flatnonzero(usable)
    lo, hi = before[index], after[index]
    elapsed_hours = (
        (times[hi] - times[lo]).astype("timedelta64[s]").astype(float) / 3600.0
    )
    valid = elapsed_hours > 0
    delta = glucose[hi] - glucose[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = np.where(valid, delta / elapsed_hours, np.nan)
    drift[index] = slope
    return drift


def _sample_interval_hours(data: pd.DataFrame) -> np.ndarray:
    """Hours each sample is credited with, clipped as ``patient_data`` does."""
    times = data[TIME]
    minutes = (
        times.shift(-1).sub(times).dt.total_seconds().div(60.0)
        .clip(lower=0.0, upper=MAX_BASAL_INTERVAL_MINUTES)
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    return minutes / 60.0


def hourly_basal_profile(
    data: pd.DataFrame,
    insulin_sensitivity_by_hour: np.ndarray,
    lookback_minutes: float = DEFAULT_FASTING_LOOKBACK_MINUTES,
    lookahead_minutes: float = DEFAULT_FASTING_LOOKAHEAD_MINUTES,
    min_samples: int = DEFAULT_MIN_FASTING_SAMPLES,
    max_drift_adjustment: float = DEFAULT_MAX_DRIFT_ADJUSTMENT_UNITS_PER_HOUR,
    apply_drift_adjustment: bool = True,
) -> list[dict[str, Any]]:
    """Per-hour basal rate from fasting delivery plus a drift correction.

    ``R(h)`` is the *median* basal rate over fasting samples in hour ``h``,
    because AID rates are spiky -- zero through a suspend, at the ceiling
    through a correction -- and a mean would track the excursions rather than
    the background.  Automatic boluses are discrete rather than a rate, so
    they are added as their total units over the fasting time in that hour.

    The drift term ``r(h) / ISF(h)`` is clipped, and an hour with too few
    fasting samples reports ``None`` rather than a number resting on a
    handful of readings.

    ``apply_drift_adjustment=False`` suppresses the correction entirely and
    reports delivery alone.  That is the right behaviour when the fitted ISF
    failed its credibility gate: dividing by a number known to be wrong, even
    under a clip, would launder an untrustworthy gain into a basal rate.
    """
    if len(insulin_sensitivity_by_hour) != HOURS_PER_DAY:
        raise ValueError("insulin_sensitivity_by_hour must have 24 entries")

    fasting = fasting_sample_mask(data, lookback_minutes, lookahead_minutes)
    drift = fasting_glucose_drift(data, fasting)
    hours = data[TIME].dt.hour.to_numpy(dtype=int)
    interval_hours = _sample_interval_hours(data)

    rate = (
        pd.to_numeric(data[BASAL_RATE_COLUMN], errors="coerce").to_numpy(dtype=float)
        if BASAL_RATE_COLUMN in data.columns
        else np.full(len(data), np.nan)
    )
    is_auto = (
        data[BOLUS_IS_AUTO].fillna(False).to_numpy(dtype=bool)
        if BOLUS_IS_AUTO in data.columns
        else np.zeros(len(data), dtype=bool)
    )
    bolus = (
        pd.to_numeric(data[BOLUS], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if BOLUS in data.columns
        else np.zeros(len(data))
    )
    auto_units = np.where(is_auto, bolus, 0.0)

    profile: list[dict[str, Any]] = []
    for hour in range(HOURS_PER_DAY):
        in_hour = fasting & (hours == hour)
        n_samples = int(np.count_nonzero(in_hour))
        rates = rate[in_hour]
        rates = rates[np.isfinite(rates)]
        fasting_hours = float(np.sum(interval_hours[in_hour]))
        auto_rate = (
            float(np.sum(auto_units[in_hour]) / fasting_hours)
            if fasting_hours > 0
            else 0.0
        )
        hour_drift = drift[in_hour]
        hour_drift = hour_drift[np.isfinite(hour_drift)]
        median_drift = float(np.median(hour_drift)) if hour_drift.size else float("nan")

        isf = float(insulin_sensitivity_by_hour[hour])
        entry: dict[str, Any] = {
            "hour": hour,
            "n_fasting_samples": n_samples,
            "fasting_hours": round(fasting_hours, 3),
            "n_drift_samples": int(hour_drift.size),
            "delivered_basal_median_units_per_hour": (
                round(float(np.median(rates)), 4) if rates.size else None
            ),
            "automatic_bolus_units_per_hour": round(auto_rate, 4),
            "glucose_drift_mg_dl_per_hour": (
                round(median_drift, 3) if np.isfinite(median_drift) else None
            ),
        }

        if n_samples < min_samples or not rates.size:
            entry["basal_units_per_hour"] = None
            entry["drift_adjustment_units_per_hour"] = None
            entry["reason"] = (
                f"only {n_samples} fasting samples in this hour, "
                f"below the minimum of {min_samples}"
                if n_samples < min_samples
                else "no usable basal rate recorded during fasting in this hour"
            )
            profile.append(entry)
            continue

        delivered = float(np.median(rates)) + auto_rate
        if apply_drift_adjustment and np.isfinite(median_drift) and isf > 0:
            adjustment = float(
                np.clip(median_drift / isf, -max_drift_adjustment, max_drift_adjustment)
            )
        else:
            adjustment = 0.0
            if not apply_drift_adjustment:
                entry["drift_adjustment_suppressed"] = (
                    "the fitted insulin sensitivity is not credible, so the "
                    "drift correction r/ISF was not applied; this hour reports "
                    "delivered rate alone"
                )
        entry["drift_adjustment_units_per_hour"] = round(adjustment, 4)
        entry["basal_units_per_hour"] = round(max(delivered + adjustment, 0.0), 4)
        profile.append(entry)

    return profile


# --------------------------------------------------------------------------
# Assembling the settings
# --------------------------------------------------------------------------


def insulin_dose(
    glucose_mg_dl: float,
    carb_grams: float,
    insulin_on_board_units: float,
    correction_factor_units_per_mg_dl: float,
    icr_units_per_gram: float,
    target_glucose_mg_dl: float = DEFAULT_TARGET_GLUCOSE_MG_DL,
) -> float:
    """The pump's dosing rule, written out against the derived settings.

    ``max(A + B - IOB, 0)`` with ``A = (glucose - target) * correction_factor``
    and ``B = carbs * ICR``.  Present so the derived profiles can be exercised
    in the units they are actually consumed in -- a correction factor is easy
    to report in the reciprocal units by accident, and this makes that visible
    in a test rather than in a figure.

    This is arithmetic, not advice; see the module disclaimer.
    """
    correction = (glucose_mg_dl - target_glucose_mg_dl) * correction_factor_units_per_mg_dl
    meal = carb_grams * icr_units_per_gram
    return float(max(correction + meal - insulin_on_board_units, 0.0))


def hourly_settings_table(
    gains: HourlyGains,
    basal_profile: list[dict[str, Any]] | None = None,
    correction_factor_withheld: str | None = None,
) -> list[dict[str, Any]]:
    """The 24-row settings table: basal rate, correction factor, ICR.

    Both conventions are reported for each of the two bolus settings, because
    they are routinely confused.  The correction factor appears as the
    reciprocal pair (ISF in mg/dL per unit, and units per mg/dL as the
    dosing formula consumes it), and the carbohydrate ratio likewise (grams
    per unit as clinicians quote it, units per gram as the formula uses it).

    ``correction_factor_withheld`` carries the reason from
    :func:`isf_level_credible`.  When it is set, the correction factor is
    ``None`` at every hour while the carbohydrate ratio is still emitted --
    which is not an inconsistency but the point: the ratio of the two gains
    survives a collapse that neither gain survives alone.  The raw ISF is
    still reported, flagged, so the collapse is visible rather than hidden
    behind a missing field.
    """
    centres = hour_centres()
    carb = gains.carb_sensitivity(centres)
    insulin = gains.insulin_sensitivity(centres)
    relative = gains.relative_insulin_profile(centres)

    rows: list[dict[str, Any]] = []
    for hour in range(HOURS_PER_DAY):
        isf = float(insulin[hour])
        carb_sensitivity = float(carb[hour])
        row: dict[str, Any] = {
            "hour": hour,
            "insulin_sensitivity_mg_dl_per_unit": round(isf, 3),
            "insulin_sensitivity_is_credible": correction_factor_withheld is None,
            "correction_factor_units_per_mg_dl": (
                round(1.0 / isf, 6)
                if isf > 0 and correction_factor_withheld is None
                else None
            ),
            "carb_sensitivity_mg_dl_per_gram": round(carb_sensitivity, 4),
            "icr_grams_per_unit": (
                round(isf / carb_sensitivity, 3) if carb_sensitivity > 0 else None
            ),
            "icr_units_per_gram": (
                round(carb_sensitivity / isf, 6) if isf > 0 else None
            ),
            # ``None`` rather than NaN when the daily mean is non-positive:
            # json.dumps writes a bare NaN, which is not valid JSON and is
            # rejected by strict parsers, so a degenerate fit would produce a
            # file that some consumers cannot read at all.
            "insulin_sensitivity_relative_to_daily_mean": (
                round(float(relative[hour]), 4)
                if np.isfinite(relative[hour])
                else None
            ),
        }
        if correction_factor_withheld is not None:
            row["correction_factor_reason"] = correction_factor_withheld
        if basal_profile is not None:
            basal = basal_profile[hour]
            row["basal_units_per_hour"] = basal["basal_units_per_hour"]
            row["basal_n_fasting_samples"] = basal["n_fasting_samples"]
            row["glucose_drift_mg_dl_per_hour"] = basal["glucose_drift_mg_dl_per_hour"]
            if basal["basal_units_per_hour"] is None:
                row["basal_reason"] = basal.get("reason")
        rows.append(row)
    return rows


def derive_pump_settings(
    data: pd.DataFrame,
    prepared: PreparedFitData,
    parameters: GlucoseResponseParameters,
    patient: int,
    fit_record: dict[str, Any] | None = None,
    basis: CircadianBasis | None = None,
    icr_prior_strength: float = 8.0,
    use_reversion: bool = True,
    target_glucose_mg_dl: float = DEFAULT_TARGET_GLUCOSE_MG_DL,
    fasting_lookback_minutes: float = DEFAULT_FASTING_LOOKBACK_MINUTES,
    min_fasting_samples: int = DEFAULT_MIN_FASTING_SAMPLES,
    min_holdout_skill: float = 0.0,
) -> dict[str, Any]:
    """Derive one subject's hourly pump settings and package them for JSON.

    The record separates what was estimated from what was assumed.  Every
    number that depends on the ICR prior is flagged, the hour-of-day shape is
    reported separately from the level it modulates, and anything that could
    not be derived appears as ``null`` with a stated reason rather than being
    quietly filled in.

    ``fit_record`` is the subject's JSON fitting record.  It is used for two
    things: to refuse outright when the subject-level fit did not succeed or
    did not generalise (:func:`fit_record_gate`), and to carry that fit's
    identifiability diagnostics into this output.  Those diagnostics are an
    *upper bound* on how well the hourly gains can be determined -- an hour
    holds a fraction of the data the pooled fit used -- so reporting hourly
    numbers without them would overstate what is known.
    """
    if fit_record is not None:
        blocking = fit_record_gate(fit_record, min_holdout_skill=min_holdout_skill)
        if blocking:
            raise PumpSettingsError("; ".join(blocking))

    gains, ladder_diagnostics = fit_hourly_gains(
        prepared,
        parameters,
        basis=basis,
        icr_prior_strength=icr_prior_strength,
        use_reversion=use_reversion,
    )
    withheld = isf_level_credible(gains)

    centres = hour_centres()
    insulin_by_hour = gains.insulin_sensitivity(centres)
    basal_profile = hourly_basal_profile(
        data,
        insulin_by_hour,
        lookback_minutes=fasting_lookback_minutes,
        min_samples=min_fasting_samples,
        apply_drift_adjustment=withheld is None,
    )
    table = hourly_settings_table(
        gains, basal_profile, correction_factor_withheld=withheld
    )

    relative = gains.relative_insulin_profile(centres)
    finite_relative = relative[np.isfinite(relative)]
    peak_hour = int(np.argmax(insulin_by_hour))
    trough_hour = int(np.argmin(insulin_by_hour))
    covered_hours = sum(1 for row in basal_profile if row["basal_units_per_hour"] is not None)

    prior_active = bool(icr_prior_strength > 0 and prepared.observed_carb_ratio)

    return {
        "schema_version": PUMP_SETTINGS_SCHEMA_VERSION,
        "patient": int(patient),
        "status": "derived",
        "disclaimer": DISCLAIMER,
        "dosing_formula": (
            "insulin = max(A + B - IOB, 0); A = (glucose - target_glucose) * "
            "correction_factor_units_per_mg_dl; B = carbs * icr_units_per_gram"
        ),
        "target_glucose_mg_dl": float(target_glucose_mg_dl),
        "settings_emitted": {
            "basal_units_per_hour": covered_hours > 0,
            "icr": True,
            "correction_factor": withheld is None,
            "correction_factor_withheld_reason": withheld,
        },
        "hourly": table,
        "basal_detail": basal_profile,
        "provenance": {
            # The single most important field in this record.
            "icr_level_prior_dominated": prior_active,
            "icr_level_note": (
                "The daily-average carbohydrate ratio is pinned by a prior read "
                "off this subject's own meal boluses, so it substantially "
                "restates their existing pump setting rather than providing "
                "independent evidence. The hour-of-day shape is not touched by "
                "the prior and is estimated from the data."
                if prior_active
                else "No ICR prior was applied; the gain ratio is unregularised "
                "and correspondingly noisy."
            ),
            "observed_carb_ratio_g_per_unit": prepared.observed_carb_ratio,
            "icr_prior_strength": float(icr_prior_strength),
            "basal_is_closed_loop_behaviour": True,
            "basal_note": (
                "These subjects are on automated insulin delivery. The basal "
                "profile describes what the controller settled on during "
                "fasting, corrected for the drift it failed to cancel. The "
                "controller delivers because glucose is high, so this is a "
                "description of a closed-loop system near steady state, not an "
                "open-loop basal requirement and not what a clinical basal test "
                "would measure."
            ),
            "shapes_held_fixed": {
                "food_peak_minutes": float(parameters.food_peak_minutes),
                "insulin_peak_minutes": float(parameters.insulin_peak_minutes),
                "reversion_tau_minutes": float(parameters.reversion_tau_minutes),
                "note": (
                    "Taken from the subject-level fit and not made "
                    "hour-dependent: a 24-point profile on an absorption time "
                    "constant is not identifiable in this data."
                ),
            },
        },
        "circadian_fit": {
            "harmonics": gains.basis.harmonics,
            "shrinkage_accepted": ladder_diagnostics["shrinkage_accepted"],
            "collapsed_to_flat_profile": ladder_diagnostics["shrinkage_is_flat_limit"],
            "shrinkage_selected_by": ladder_diagnostics["shrinkage_selected_by"],
            "validated_on_held_out_days": ladder_diagnostics[
                "validated_on_held_out_days"
            ],
            "holdout_every_n_days": ladder_diagnostics["holdout_every_n_days"],
            "amplitude_cap": ladder_diagnostics["amplitude_cap"],
            "largest_insulin_peak_to_trough_on_ladder": ladder_diagnostics[
                "largest_insulin_peak_to_trough_on_ladder"
            ],
            "in_sample": ladder_diagnostics["in_sample"],
            "ladder": ladder_diagnostics["ladder"],
            "mean_insulin_sensitivity_mg_dl_per_unit": round(
                gains.mean_insulin_sensitivity, 3
            ),
            "mean_carb_sensitivity_mg_dl_per_gram": round(
                gains.mean_carb_sensitivity, 4
            ),
            "auto_insulin_gain_mg_dl_per_unit": round(gains.auto_insulin_gain, 3),
            "reversion_fraction": round(gains.reversion_gain, 4),
            "insulin_sensitivity_peak_hour": peak_hour,
            "insulin_sensitivity_trough_hour": trough_hour,
            "insulin_sensitivity_peak_to_trough_ratio": (
                round(float(np.max(finite_relative) / np.min(finite_relative)), 4)
                if finite_relative.size and np.min(finite_relative) > 0
                else None
            ),
        },
        "coverage": {
            "n_windows": prepared.n_windows,
            "n_meal_windows": prepared.n_meal_windows,
            "n_correction_windows": prepared.n_correction_windows,
            "n_quiet_windows": prepared.n_quiet_windows,
            "n_days": prepared.n_days,
            "hours_with_basal_estimate": covered_hours,
            "fasting_lookback_minutes": float(fasting_lookback_minutes),
            "min_fasting_samples": int(min_fasting_samples),
        },
        # Carried over verbatim from the subject-level fit.  These describe
        # how well the POOLED gains were determined and are therefore a
        # ceiling on the hourly ones: an individual hour holds a fraction of
        # the windows the pooled fit used, so its gains are necessarily worse
        # determined than these numbers suggest.  A high
        # carb_insulin_estimate_correlation (it runs +0.67 to +0.91 across
        # this cohort) means the two gains traded off against each other
        # during fitting, which is exactly the ridge the ICR prior exists to
        # cut across.
        "subject_level_identifiability": (
            (fit_record or {}).get("identifiability") or None
        ),
        "subject_level_holdout": ((fit_record or {}).get("holdout") or {}).get("test"),
        "subject_level_generalisation": _generalisation_note(fit_record),
        # Weaknesses in the underlying fit that did not disqualify it. The
        # hourly numbers carry no trace of these, so they are reported rather
        # than left to be rediscovered from the fitting record.
        "subject_level_caveats": (
            fit_record_caveats(fit_record) if fit_record is not None else None
        ),
    }


def _generalisation_note(fit_record: dict[str, Any] | None) -> dict[str, Any] | None:
    """Flag a subject-level fit that generalises only marginally.

    Such a subject is not refused -- its fit does beat a flat line on held-out
    days, which is the bar :func:`fit_record_gate` enforces.  But an
    hour-of-day refinement inherits whatever evidence the pooled fit had, so a
    fit that clears the bar by a fraction of a percent supports a good deal
    less than one that clears it comfortably, and nothing in the hourly
    numbers themselves shows that.
    """
    if fit_record is None:
        return None
    skill = ((fit_record.get("holdout") or {}).get("test") or {}).get("skill_vs_flat")
    if skill is None:
        return None
    marginal = skill < MARGINAL_HOLDOUT_SKILL
    return {
        "holdout_skill_vs_flat": round(float(skill), 5),
        "marginal": marginal,
        "threshold": MARGINAL_HOLDOUT_SKILL,
        "note": (
            "The subject-level fit beats a flat line on held-out days only "
            "marginally, so the hourly profiles derived from it rest on "
            "thinner evidence than their own spread suggests. Treat the shape "
            "as provisional."
            if marginal
            else "The subject-level fit generalises comfortably to held-out days."
        ),
    }


def refusal_record(patient: int, reason: str) -> dict[str, Any]:
    """A record for a subject whose settings could not be derived.

    Written in place of the settings rather than instead of a file, so a
    refusal is visible in the output store alongside the successes instead of
    being an absence someone has to notice.
    """
    return {
        "schema_version": PUMP_SETTINGS_SCHEMA_VERSION,
        "patient": int(patient),
        "status": "refused",
        "reason": reason,
        "disclaimer": DISCLAIMER,
        "hourly": None,
    }
