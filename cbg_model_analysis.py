"""Meal/insulin CBG response model.

The model answers one question: of the glucose excursion that follows a
carbohydrate entry, how much is the carbohydrate pushing glucose up and how
much is insulin pulling it down?  Separating those two is only possible if the
model can represent their *balance*, so effects here are cumulative rather
than transient.

Structure
---------
For a trajectory anchored at time ``t0`` with glucose ``G(t0)``::

    G(t) = G(t0)
         + carb_sensitivity    * sum_j carbs_j * [A_c(t - tc_j) - A_c(t0 - tc_j)]
         - insulin_sensitivity * sum_k units_k * [A_i(t - ti_k) - A_i(t0 - ti_k)]
         - insulin_sensitivity_auto * (same, for closed-loop insulin)
         + reversion_fraction  * (G_ref - G(t0)) * [1 - exp(-(t - t0) / tau)]

The last term is regression toward the subject's own typical glucose
``G_ref``.  Anchoring a trajectory at a single reading means anchoring at
whatever that reading happened to be, and glucose drifts back toward its
usual level afterwards; without a term for it, that pull is absorbed by
whichever input happens to be present.  It matters most for correction
windows, which are anchored precisely when glucose was unusually high -- the
subsequent fall is partly the correction working and partly reversion, and
attributing all of it to insulin would inflate ``insulin_sensitivity``.
Crucially this column is signed by how far the anchor sat from ``G_ref``, so
unlike a plain linear drift it is not collinear with the carbohydrate curve.

``A_c`` and ``A_i`` are *cumulative* response fractions rising from 0 to 1:
``A(t)`` is the share of a dose that has already acted.  Their difference
produces the familiar rise-and-fall excursion on its own, while the level the
curve settles at encodes whether the meal was over- or under-covered.  An
earlier version of this module used a transient bump for both effects, which
forced glucose back to its starting value by construction and so could not
represent that balance at all.

Relation to the physiological literature
----------------------------------------
Hovorka et al. (2004, *Physiol. Meas.* 25:905-920) model gut glucose
appearance as a two-compartment chain,

    U_G(t) = D_G * A_G * t * exp(-t / t_max,G) / t_max,G**2

which is a Gamma (Erlang-2) *density* peaking at ``t_max,G``, reported there
as 40 minutes with carbohydrate bioavailability ``A_G = 0.8``.  That is a rate
of glucose appearance; the glucose it has contributed by time ``t`` is its
integral.  ``response_rate`` here is exactly that density normalised to unit
peak, and ``response_fraction`` is its normalised integral -- so
``food_peak_minutes`` is directly comparable to Hovorka's ``t_max,G``, and
``carb_sensitivity`` folds together ``A_G`` and the glucose distribution
volume.

Subcutaneous insulin passes through a further absorption chain before it
acts, so its effect curve is given one more compartment than carbohydrate
(``INSULIN_RESPONSE_ORDER`` of 3 against ``CARB_RESPONSE_ORDER`` of 2).

The clinical rules of thumb give a useful consistency check that the fitter
uses as a prior: with ``ICR = 500 / TDD`` grams per unit and
``ISF = 1800 / TDD`` mg/dL per unit, the implied rise per gram is
``ISF / ICR = 1800 / 500 = 3.6`` mg/dL/g whatever the total daily dose.  So
``carb_sensitivity / insulin_sensitivity`` should land near ``1 / ICR`` for
the subject's own carbohydrate ratio -- a linear relation between the two
gains, which is precisely the direction the data struggle to pin down.

Two parameters set the response *shapes* (``food_peak_minutes`` and
``insulin_peak_minutes``, plus ``reversion_tau_minutes`` when the optional
reversion term is enabled) and three set its *gains* (the sensitivities).
The model is linear in the gains, which :mod:`cbg_parameter_fitting` exploits
to fit them in closed form rather than by search.

The shapes are **hyperparameters**: they are set from clamp and tracer
studies and held fixed, because they are properties of a meal and a delivery
occasion rather than of a subject, and because fitting them drove a quarter
of the cohort onto the search bounds.  ``CARB_PEAK_PRESETS`` and
``INSULIN_PEAK_PRESETS`` carry the literature values and their sources.

Closed-loop insulin (AID basal and automatic boluses) is carried in its own
column with its own gain.  It is delivered *because* glucose is high, so a
gain fitted against it is confounded by that feedback; keeping it separate
stops the confounding from contaminating ``insulin_sensitivity``, which is
estimated from user-initiated insulin only.

This is a descriptive model for retrospective comparison with CGM records.  It
must never be used to calculate an insulin dose.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd


SAMPLE_MINUTES = 5

# How far back doses are gathered, and where the cumulative kernels are
# truncated.  This is a numerical horizon, not a fitted quantity: the Erlang
# kernels are ~99% complete by three times their peak time, and the largest
# peak time the fitter will consider is 180 minutes.
ACTION_HORIZON_MINUTES = 600.0

# Number of compartments in each response chain.  Carbohydrate uses the
# two-compartment gut model of Hovorka et al. (2004); subcutaneous insulin
# gets a third for the absorption-then-action lag.  Both are integers so the
# cumulative curve has a closed form and needs no special functions.
CARB_RESPONSE_ORDER = 2
INSULIN_RESPONSE_ORDER = 3

# --------------------------------------------------------------------------
# Response shapes as hyperparameters
# --------------------------------------------------------------------------
# ``food_peak_minutes`` and ``insulin_peak_minutes`` are *hyperparameters*:
# they are set from the pharmacological literature and held fixed, not fitted
# to the CGM record.  Two reasons, one structural and one empirical.
#
# Structurally, both are properties of an *occasion* rather than of a subject.
# The carbohydrate peak depends on what was eaten -- glycemic index, fat,
# protein, fibre, liquid against solid -- and on how fast the stomach emptied
# that day.  The insulin peak depends on the formulation, the infusion site
# and its age, the dose size and local blood flow.  The fitter sees one value
# per subject pooled over every window, so the quantity it would estimate is
# an average over a distribution the data cannot resolve.
#
# Empirically, fitting them did not produce physiology.  Across the 25
# subjects the search pinned ``food_peak_minutes`` at its 15-minute floor for
# five of them and pushed it to 174 minutes for another, while
# ``insulin_peak_minutes`` ran from 53 to 263 minutes.  Those extremes are the
# optimiser absorbing unexplained residual along the carbohydrate--insulin
# ridge, not a measurement of gut or subcutaneous kinetics.
#
# The values below are population means from euglycemic clamp and tracer
# studies.  See ``doc/analysis_chain.tex``, "What the response shapes depend
# on", for the derivation and the caveats.
#
# Carbohydrate: the peak of the gut glucose *appearance rate*.
#   fast   Liquid or high-glycemic-index carbohydrate with little fat or
#          protein -- juice, glucose tablets, white bread.  Louie et al.
#          (2012, Nutrients 5:1-9) measured peak blood glucose 16.9 min
#          earlier after a high-GI than a low-GI breakfast (43 vs 60 min).
#   mixed  Hovorka et al. (2004) t_max,G = 40 min, fitted to mixed meals.
#          The default.
#   slow   Low-GI, or a meal carrying substantial fat or protein.  Smart et
#          al. (2013, Diabetes Care 36:3897) found fat and protein raise
#          glucose additively from 3 to 5 h after the meal; Bell et al.
#          (2015, Diabetes Care 38:1008) report glucose sometimes *lower* in
#          the first 2-3 h after a fatty meal, from delayed gastric emptying.
CARB_PEAK_PRESETS: dict[str, float] = {
    "fast": 25.0,
    "mixed": 40.0,
    "slow": 70.0,
}

# Insulin: the peak of the glucose-lowering *action rate*, measured from
# delivery, which is what a clamp reports as t(GIR_max) -- not the peak serum
# concentration, which comes roughly 50 min earlier.
#   rapid        Lispro, aspart, glulisine.  Mudaliar et al. (1999, Diabetes
#                Care 22:1501-6) measured t(GIR_max) for aspart at 94 min
#                (abdomen), 111 (deltoid) and 145 (thigh); Cengiz et al.
#                (2010, Diabetes Care 33:1009-11) report 116 +/- 8 min for
#                lispro.  Pump infusion sets sit on the abdomen, so the
#                default takes the lower end of that spread.  The default.
#   ultra_rapid  Faster aspart, ultra-rapid lispro.  Clamp studies put these
#                roughly 5-10 min ahead of the rapid analogues, not an hour:
#                Pieber et al. (2019, Diabetes Obes Metab 21:2068) measured
#                onset 8.9 min earlier and early t(50% GIR_max) 11.8 min
#                shorter than aspart.
#   regular      Regular human insulin.  Mudaliar et al. measured t(GIR_max)
#                at 173-193 min across the three sites.
INSULIN_PEAK_PRESETS: dict[str, float] = {
    "ultra_rapid": 90.0,
    "rapid": 100.0,
    "regular": 185.0,
}

DEFAULT_CARB_PEAK_PRESET = "mixed"
DEFAULT_INSULIN_PEAK_PRESET = "rapid"


def resolve_peak_minutes(value: str | float, presets: dict[str, float]) -> float:
    """Turn a preset name or an explicit minute count into minutes.

    Lets a caller write ``"slow"`` or ``70`` and mean the same thing, so the
    CLI and the library agree on what a shape setting is.
    """
    if isinstance(value, str):
        key = value.strip().lower().replace("-", "_")
        if key in presets:
            return float(presets[key])
        try:
            minutes = float(key)
        except ValueError:
            raise ValueError(
                f"{value!r} is neither a preset ({', '.join(sorted(presets))}) "
                "nor a number of minutes"
            ) from None
    else:
        minutes = float(value)
    if not minutes > 0:
        raise ValueError("a peak time must be positive")
    return minutes


# Column names the model expects, produced by ``patient_data.load_patient_data``.
TIME = "EventDateTime"
GLUCOSE = "CGM"
CARBS = "CarbSize"
BOLUS = "TotalBolusInsulinDelivered"
BOLUS_IS_AUTO = "bolus_is_automatic"
BASAL_UNITS = "basal_units_delivered"
BASAL_REFERENCE_UNITS = "basal_reference_units"


@dataclass(frozen=True)
class GlucoseResponseParameters:
    """Interpretable parameters of the CBG meal/insulin response model.

    ``carb_sensitivity`` is the *total* rise in mg/dL per gram of carbohydrate
    once absorption is complete; ``insulin_sensitivity`` is the total fall in
    mg/dL per unit of user-initiated insulin.  Both are asymptotic totals, not
    peak heights -- a change from the previous model, where they scaled a bump
    that returned to zero.

    ``insulin_sensitivity_auto`` applies to closed-loop insulin (AID basal
    deviation and automatic boluses).  It is reported for completeness but is
    confounded by the controller's feedback and should not be read as a
    physiological sensitivity.

    ``reversion_fraction`` is the share of the gap between the anchor and the
    subject's usual level that closes over the window.  It is optional and
    the fitter leaves it at zero by default: it predicts well but absorbs the
    insulin effect it is meant to sit beside.  See
    ``cbg_parameter_fitting.fit_glucose_response_parameters``.

    The peak times locate the maximum of each response *rate*; the cumulative
    curves they generate have no hard end, so the previous ``*_duration``
    parameters and their ``duration > peak`` constraint are gone.  They are
    **hyperparameters**, defaulted from ``CARB_PEAK_PRESETS`` and
    ``INSULIN_PEAK_PRESETS`` and held fixed while the gains are fitted; see
    the comment on those tables for why, and for the clamp and tracer studies
    the numbers come from.
    """

    # 3.6 mg/dL per gram is the rules-of-500-and-1800 ratio, and 45 mg/dL/U a
    # mid-range ISF: both are starting values for the gains, which ARE fitted.
    # The two peak times are not fitted by default -- they are the model's
    # hyperparameters, taken from the literature presets above.
    carb_sensitivity: float = 3.6
    insulin_sensitivity: float = 45.0
    insulin_sensitivity_auto: float = 45.0
    reversion_fraction: float = 0.3
    food_peak_minutes: float = CARB_PEAK_PRESETS[DEFAULT_CARB_PEAK_PRESET]
    insulin_peak_minutes: float = INSULIN_PEAK_PRESETS[DEFAULT_INSULIN_PEAK_PRESET]
    # Not fitted: redundant with insulin_peak_minutes, which measures the lag
    # from delivery.  Retained at zero so the IOB curve and figures keep an
    # explicit, inspectable delay knob.
    bolus_delay_minutes: float = 0.0
    reversion_tau_minutes: float = 150.0
    post_meal_window_minutes: float = 240.0

    @property
    def shape_vector(self) -> np.ndarray:
        """The parameters the response curves are nonlinear in.

        ``bolus_delay_minutes`` is deliberately absent.  A delay and a peak
        time both just move the insulin action curve later, and fits confirm
        only their sum is identified: holding the data fixed and raising the
        delay ceiling from 60 to 120 minutes moved the split around while the
        total peak stayed at 108-164 minutes.  ``insulin_peak_minutes`` now
        carries the whole lag, measured from delivery, and the delay field is
        kept at zero for the IOB and plotting paths.  Measuring the peak from
        delivery is also what makes it comparable to a clamp's t(GIR_max),
        which is how the literature value is set.

        This vector is still the fitter's search space when it is asked to
        fit the shapes, but by default it is held at its hyperparameter
        values and only the gains are solved.
        """
        return np.array(
            [
                self.food_peak_minutes,
                self.insulin_peak_minutes,
                self.reversion_tau_minutes,
            ],
            dtype=float,
        )

    @property
    def gain_vector(self) -> np.ndarray:
        """The four parameters the model is linear in, in design-column order."""
        return np.array(
            [
                self.carb_sensitivity,
                self.insulin_sensitivity,
                self.insulin_sensitivity_auto,
                self.reversion_fraction,
            ],
            dtype=float,
        )

    def with_shape(self, shape: np.ndarray) -> GlucoseResponseParameters:
        food_peak, insulin_peak, reversion_tau = (float(value) for value in shape)
        return replace(
            self,
            food_peak_minutes=food_peak,
            insulin_peak_minutes=insulin_peak,
            reversion_tau_minutes=reversion_tau,
        )

    def with_gains(self, gains: np.ndarray) -> GlucoseResponseParameters:
        carb, insulin, insulin_auto, reversion = (float(value) for value in gains)
        return replace(
            self,
            carb_sensitivity=carb,
            insulin_sensitivity=insulin,
            insulin_sensitivity_auto=insulin_auto,
            reversion_fraction=reversion,
        )


# --------------------------------------------------------------------------
# Response kernels
# --------------------------------------------------------------------------


def response_rate(
    elapsed_minutes: np.ndarray | pd.Series | float,
    peak_minutes: float,
    order: int = CARB_RESPONSE_ORDER,
) -> np.ndarray:
    """Unit-height response *rate* at ``elapsed_minutes`` after a dose.

    An Erlang-``order`` density scaled to peak at exactly ``peak_minutes``.
    At ``order=2`` this is the gut absorption rate of Hovorka et al. (2004)
    normalised to unit height.  It describes how fast a dose is acting and is
    what the daily figures draw as an activity curve;
    :func:`response_fraction` is its normalised integral, which is what the
    glucose prediction uses.
    """
    if peak_minutes <= 0:
        raise ValueError("peak_minutes must be positive")
    if order < 2:
        raise ValueError("order must be at least 2 for a curve with a peak")
    elapsed = np.asarray(elapsed_minutes, dtype=float)
    shape = order - 1
    scaled = np.clip(elapsed / peak_minutes, 0.0, None)
    rate = scaled**shape * np.exp(shape * (1.0 - scaled))
    return np.where(elapsed > 0, rate, 0.0)


def response_fraction(
    elapsed_minutes: np.ndarray | pd.Series | float,
    peak_minutes: float,
    order: int = CARB_RESPONSE_ORDER,
) -> np.ndarray:
    """Fraction of a dose that has acted by ``elapsed_minutes``.

    The normalised integral of :func:`response_rate`: a regularised lower
    incomplete gamma ``P(order, x)``, rising monotonically from 0 to 1.  For
    integer ``order`` it expands to the closed form used here,
    ``1 - exp(-x) * sum_m x**m / m!``.

    Using the integral rather than the rate is what lets the model carry a net
    effect once a dose has finished acting -- the quantity that decides
    whether a meal was over- or under-covered.
    """
    if peak_minutes <= 0:
        raise ValueError("peak_minutes must be positive")
    if order < 2:
        raise ValueError("order must be at least 2 for a curve with a peak")
    elapsed = np.asarray(elapsed_minutes, dtype=float)
    shape = order - 1
    # The Erlang rate parameter that puts the density's peak at peak_minutes.
    x = np.clip(elapsed, 0.0, None) * shape / peak_minutes
    series = np.ones_like(x)
    term = np.ones_like(x)
    for m in range(1, order):
        term = term * x / m
        series = series + term
    acted = 1.0 - np.exp(-x) * series
    return np.where(elapsed > 0, acted, 0.0)


def remaining_fraction(
    elapsed_minutes: np.ndarray | pd.Series | float,
    peak_minutes: float,
    order: int = INSULIN_RESPONSE_ORDER,
) -> np.ndarray:
    """Fraction of a dose still to act -- insulin on board, as a fraction."""
    return 1.0 - response_fraction(elapsed_minutes, peak_minutes, order)


# --------------------------------------------------------------------------
# The window: the single numeric interchange type
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ResponseWindow:
    """One anchored trajectory, reduced to plain arrays ready for the model.

    Offsets follow one convention throughout: ``*_at_anchor_minutes`` is how
    long *before the anchor* an event occurred, so a dose taken 30 minutes
    before the anchor has an offset of ``+30``.  The elapsed time since that
    dose, at trajectory time ``t``, is therefore ``t + offset``.

    Every carbohydrate entry inside the window is carried in ``carb_grams``,
    not just the one at the anchor.  The previous implementation counted a
    later meal's bolus but not its carbohydrate, which biased the fit against
    insulin.
    """

    anchor_time: pd.Timestamp
    anchor_kind: str  # "meal", "correction", or "quiet"
    day: pd.Timestamp
    elapsed_minutes: np.ndarray
    observed_glucose: np.ndarray
    baseline_glucose: float
    reference_glucose: float  # the subject's typical level, for the reversion term

    carb_grams: np.ndarray
    carb_at_anchor_minutes: np.ndarray

    user_insulin_units: np.ndarray
    user_insulin_at_anchor_minutes: np.ndarray

    auto_insulin_units: np.ndarray
    auto_insulin_at_anchor_minutes: np.ndarray

    @property
    def n_points(self) -> int:
        return int(self.elapsed_minutes.size)

    @property
    def anchor_carb_grams(self) -> float:
        """Carbohydrate entered at the anchor itself (0 for a correction)."""
        at_anchor = np.isclose(self.carb_at_anchor_minutes, 0.0)
        return float(self.carb_grams[at_anchor].sum()) if at_anchor.any() else 0.0

    @property
    def total_carb_grams(self) -> float:
        return float(self.carb_grams.sum())

    @property
    def total_user_insulin_units(self) -> float:
        return float(self.user_insulin_units.sum())


def _cumulative_effect(
    elapsed_minutes: np.ndarray,
    doses: np.ndarray,
    at_anchor_minutes: np.ndarray,
    peak_minutes: float,
    order: int,
    delay_minutes: float = 0.0,
) -> np.ndarray:
    """Summed dose-weighted response, measured as a change since the anchor.

    Subtracting the value at the anchor is what makes the prediction pass
    through the observed glucose at ``t = 0``: only the action that happens
    *after* the anchor moves the curve.
    """
    effect = np.zeros_like(elapsed_minutes, dtype=float)
    if doses.size == 0:
        return effect
    since_dose = elapsed_minutes[:, None] + at_anchor_minutes[None, :] - delay_minutes
    at_anchor = at_anchor_minutes - delay_minutes
    acted = response_fraction(since_dose, peak_minutes, order)
    acted_at_anchor = response_fraction(at_anchor, peak_minutes, order)
    return np.sum((acted - acted_at_anchor[None, :]) * doses[None, :], axis=1)


@dataclass(frozen=True)
class _EventPairs:
    """Every (observation, dose) pairing for one input, flattened.

    The design columns are sums over doses at each observation time.  Holding
    those sums as flat arrays lets the whole dataset be evaluated in a handful
    of vectorised calls instead of a Python loop per window, which is what
    makes repeated evaluation during fitting affordable.
    """

    row: np.ndarray  # index of the observation this pairing contributes to
    dose: np.ndarray  # grams or units
    elapsed_minutes: np.ndarray  # observation time since the anchor
    at_anchor_minutes: np.ndarray  # anchor time since the dose

    @classmethod
    def build(
        cls,
        windows: list[ResponseWindow],
        row_offsets: np.ndarray,
        doses_of: str,
        offsets_of: str,
    ) -> _EventPairs:
        row, dose, elapsed, at_anchor = [], [], [], []
        for index, window in enumerate(windows):
            doses = getattr(window, doses_of)
            offsets = getattr(window, offsets_of)
            if doses.size == 0 or window.n_points == 0:
                continue
            n_points = window.n_points
            row.append(
                np.repeat(row_offsets[index] + np.arange(n_points), doses.size)
            )
            dose.append(np.tile(doses, n_points))
            at_anchor.append(np.tile(offsets, n_points))
            elapsed.append(np.repeat(window.elapsed_minutes, doses.size))
        if not row:
            empty = np.array([], dtype=float)
            return cls(np.array([], dtype=int), empty, empty, empty)
        return cls(
            np.concatenate(row),
            np.concatenate(dose),
            np.concatenate(elapsed),
            np.concatenate(at_anchor),
        )

    def column(self, n_rows: int, peak_minutes: float, order: int, delay: float) -> np.ndarray:
        """Dose-weighted cumulative effect, summed into one column."""
        if self.row.size == 0:
            return np.zeros(n_rows, dtype=float)
        acted = response_fraction(
            self.elapsed_minutes + self.at_anchor_minutes - delay, peak_minutes, order
        )
        acted_at_anchor = response_fraction(
            self.at_anchor_minutes - delay, peak_minutes, order
        )
        return np.bincount(
            self.row, weights=self.dose * (acted - acted_at_anchor), minlength=n_rows
        )


@dataclass(frozen=True)
class FlatDesign:
    """Every window stacked into flat arrays, ready for repeated evaluation."""

    windows: tuple[ResponseWindow, ...]
    row_offsets: np.ndarray  # first row index of each window
    elapsed_minutes: np.ndarray
    observed_glucose: np.ndarray
    baseline_glucose: np.ndarray
    reference_gap: np.ndarray  # G_ref - baseline, the reversion term's amplitude
    weights: np.ndarray
    carb: _EventPairs
    user_insulin: _EventPairs
    auto_insulin: _EventPairs

    @property
    def n_rows(self) -> int:
        return int(self.elapsed_minutes.size)

    @property
    def n_windows(self) -> int:
        return len(self.windows)


def flatten_windows(
    windows: list[ResponseWindow], equal_window_weight: bool = True
) -> FlatDesign:
    """Stack windows for vectorised evaluation.

    With ``equal_window_weight``, each window is weighted by
    ``1 / sqrt(n_points)`` so that every meal counts the same regardless of
    how many CGM samples survived in its window.  Without it, subjects with
    many long windows dominate the pooled objective -- subject 7 contributes
    583 meals against subject 15's 99.
    """
    if not windows:
        raise ValueError("no windows to flatten")
    counts = np.array([window.n_points for window in windows], dtype=int)
    row_offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
    weight_per_window = (
        1.0 / np.sqrt(counts) if equal_window_weight else np.ones_like(counts, dtype=float)
    )
    return FlatDesign(
        windows=tuple(windows),
        row_offsets=row_offsets,
        elapsed_minutes=np.concatenate([w.elapsed_minutes for w in windows]),
        observed_glucose=np.concatenate([w.observed_glucose for w in windows]),
        baseline_glucose=np.repeat(
            np.array([w.baseline_glucose for w in windows], dtype=float), counts
        ),
        reference_gap=np.repeat(
            np.array(
                [w.reference_glucose - w.baseline_glucose for w in windows], dtype=float
            ),
            counts,
        ),
        weights=np.repeat(weight_per_window, counts),
        carb=_EventPairs.build(windows, row_offsets, "carb_grams", "carb_at_anchor_minutes"),
        user_insulin=_EventPairs.build(
            windows, row_offsets, "user_insulin_units", "user_insulin_at_anchor_minutes"
        ),
        auto_insulin=_EventPairs.build(
            windows, row_offsets, "auto_insulin_units", "auto_insulin_at_anchor_minutes"
        ),
    )


def design_columns(
    flat: FlatDesign, shape: np.ndarray, include_reversion: bool = True
) -> np.ndarray:
    """Return the ``(n_rows, 4)`` design matrix at the given shape parameters.

    Columns match :attr:`GlucoseResponseParameters.gain_vector`: carbohydrate,
    user insulin (negated, so a positive sensitivity lowers glucose),
    closed-loop insulin (likewise), and reversion toward the usual level.

    Because the model is linear in those four gains, this matrix *is* the
    model at a given shape -- the fitter solves the gains from it in closed
    form, and its condition number measures how separable the carbohydrate
    and insulin effects actually are for a given subject.
    """
    food_peak, insulin_peak, reversion_tau = (float(v) for v in shape)
    if reversion_tau <= 0:
        raise ValueError("reversion_tau_minutes must be positive")
    n_rows = flat.n_rows
    # Disabled by zeroing the column rather than by constraining its gain: a
    # zero column solves to a zero gain in the least-squares step without any
    # special-casing of the bounds.
    reversion = (
        flat.reference_gap * (1.0 - np.exp(-flat.elapsed_minutes / reversion_tau))
        if include_reversion
        else np.zeros(n_rows, dtype=float)
    )
    return np.column_stack(
        [
            flat.carb.column(n_rows, food_peak, CARB_RESPONSE_ORDER, 0.0),
            -flat.user_insulin.column(n_rows, insulin_peak, INSULIN_RESPONSE_ORDER, 0.0),
            -flat.auto_insulin.column(n_rows, insulin_peak, INSULIN_RESPONSE_ORDER, 0.0),
            reversion,
        ]
    )


def combine_columns(columns: np.ndarray, gains: np.ndarray) -> np.ndarray:
    """Weight design columns by their gains and sum them.

    Written as an elementwise product and a reduction rather than the obvious
    matrix-vector product.  numpy 2.2's BLAS matvec kernel raises spurious
    "divide by zero"/"overflow" RuntimeWarnings on well-conditioned inputs of
    this shape -- reproducible with purely random data, and the results are
    bit-identical to this form -- which would otherwise bury real warnings in
    noise on every fit.
    """
    return (columns * gains[None, :]).sum(axis=1)


def predict_flat(flat: FlatDesign, parameters: GlucoseResponseParameters) -> np.ndarray:
    """Predicted glucose for every stacked observation.  The forward model."""
    columns = design_columns(flat, parameters.shape_vector)
    return flat.baseline_glucose + combine_columns(columns, parameters.gain_vector)


def design_matrix(window: ResponseWindow, shape: np.ndarray) -> np.ndarray:
    """Design matrix for a single window -- a thin wrapper over the flat path."""
    return design_columns(flatten_windows([window]), shape)


def predict_window(
    window: ResponseWindow, parameters: GlucoseResponseParameters
) -> np.ndarray:
    """Predicted glucose over one window.

    Both the parameter fitter and the daily figures reach the response
    equation through this path, so there is one implementation in the project
    rather than the three that previously drifted apart.
    """
    return predict_flat(flatten_windows([window]), parameters)


def predict_window_components(
    window: ResponseWindow,
    parameters: GlucoseResponseParameters,
) -> dict[str, np.ndarray]:
    """Per-term breakdown of :func:`predict_window`, for plots and inspection."""
    columns = design_matrix(window, parameters.shape_vector)
    terms = columns * parameters.gain_vector[None, :]
    return {
        "g_food": terms[:, 0],
        "g_insulin_user": terms[:, 1],
        "g_insulin_auto": terms[:, 2],
        "g_reversion": terms[:, 3],
        "g_insulin": terms[:, 1] + terms[:, 2],
        "prediction": window.baseline_glucose + terms.sum(axis=1),
    }


# --------------------------------------------------------------------------
# Window extraction
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class WindowSelection:
    """Which trajectories to build, and how clean they have to be.

    Defaults aim at identifiability rather than at using every meal.  The
    carbohydrate and insulin inputs are strongly correlated in this dataset
    (``corr(carbs, meal bolus)`` runs 0.47 to 0.94 across subjects) because a
    meal is nearly always bolused in proportion to its size.  Correction
    windows -- insulin with no food -- and lightly-bolused meals are what
    break that correlation, so they are kept deliberately.
    """

    post_meal_window_minutes: float = 240.0
    min_carb_grams: float = 10.0
    min_coverage: float = 0.5
    include_correction_windows: bool = True
    min_correction_units: float = 0.5
    correction_quiet_minutes: float = 60.0
    exclude_overlapping_meals: bool = False
    # Windows containing neither carbohydrate nor user insulin.  Their
    # carbohydrate and user-insulin columns are identically zero, so they
    # carry no information about those two gains and instead pin down the
    # nuisance terms -- reversion toward the subject's usual level, and the
    # closed loop's own effect.  Without them the reversion gain is free to
    # be tuned to suit the meal windows, and it will absorb the meal response
    # it is supposed to be separating out.
    include_quiet_windows: bool = True
    quiet_window_stride_minutes: float = 180.0
    # Cap quiet windows relative to informative ones, so that equal per-window
    # weighting does not hand the objective to the nuisance terms.
    max_quiet_window_ratio: float = 1.0
    # Basal deviation is recorded every five minutes, which would put ~120
    # separate events in every window's history.  The response kernel is
    # smooth over far longer than this, so binning them loses nothing
    # measurable and cuts the work by roughly the bin width over five minutes.
    basal_bin_minutes: float = 15.0
    # Anchoring on a single CGM reading imports that reading's noise into
    # every point of the window as a common offset.  A short centred median
    # takes most of it out without moving the anchor.
    baseline_median_points: int = 3


def _event_arrays(
    frame: pd.DataFrame, column: str, times: np.ndarray, return_mask: bool = False
) -> tuple[np.ndarray, ...]:
    """Times and positive values of one event column, as plain arrays.

    With ``return_mask`` the row mask is returned too, so a caller can align
    another per-row column (such as the automatic-bolus flag) to exactly the
    rows that were kept.
    """
    if column not in frame.columns:
        empty_times = np.array([], dtype="datetime64[ns]")
        empty = np.array([], dtype=float)
        keep = np.zeros(len(frame), dtype=bool)
        return (empty_times, empty, keep) if return_mask else (empty_times, empty)
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
    keep = np.isfinite(values) & (values > 0)
    if return_mask:
        return times[keep], values[keep], keep
    return times[keep], values[keep]


def _slice_events(
    event_times: np.ndarray,
    event_values: np.ndarray,
    anchor_time: np.datetime64,
    start: np.datetime64,
    end: np.datetime64,
) -> tuple[np.ndarray, np.ndarray]:
    """Events within ``[start, end]``, with offsets measured from the anchor."""
    first = int(np.searchsorted(event_times, start, side="left"))
    last = int(np.searchsorted(event_times, end, side="right"))
    selected_times = event_times[first:last]
    offsets = (anchor_time - selected_times).astype("timedelta64[s]").astype(float) / 60.0
    return event_values[first:last], offsets


def extract_windows(
    data: pd.DataFrame,
    selection: WindowSelection = WindowSelection(),
    history: pd.DataFrame | None = None,
) -> list[ResponseWindow]:
    """Build every usable response window from a subject record.

    ``data`` supplies the glucose trajectories and the anchors; ``history``,
    when given, supplies the dose events, so a single day can be plotted with
    the insulin that was delivered before midnight still accounted for.

    This is the only function in the model that knows about DataFrames and
    column names.  Everything downstream works on :class:`ResponseWindow`.
    """
    required = {TIME, GLUCOSE}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(
            f"data is missing required column(s): {', '.join(sorted(missing))}"
        )
    if selection.post_meal_window_minutes <= 0:
        raise ValueError("post_meal_window_minutes must be positive")

    ordered = data.sort_values(TIME).copy()
    ordered[GLUCOSE] = pd.to_numeric(ordered[GLUCOSE], errors="coerce")
    times = ordered[TIME].to_numpy(dtype="datetime64[ns]")
    glucose = ordered[GLUCOSE].to_numpy(dtype=float)
    days = (
        ordered[TIME].dt.normalize().to_numpy()
        if "date" not in ordered.columns
        else ordered["date"].to_numpy()
    )

    source = ordered if history is None else history.sort_values(TIME).copy()
    source_times = source[TIME].to_numpy(dtype="datetime64[ns]")

    carb_times, carb_values = _event_arrays(source, CARBS, source_times)
    bolus_times, bolus_values, bolus_keep = _event_arrays(
        source, BOLUS, source_times, return_mask=True
    )
    # Reuse the mask ``_event_arrays`` already applied, so the automatic/user
    # split cannot drift out of step with which boluses were kept.
    if BOLUS_IS_AUTO in source.columns:
        is_auto = source[BOLUS_IS_AUTO].fillna(False).to_numpy(dtype=bool)[bolus_keep]
    else:
        is_auto = np.zeros(bolus_values.size, dtype=bool)
    user_bolus_times, user_bolus_values = bolus_times[~is_auto], bolus_values[~is_auto]
    auto_bolus_times, auto_bolus_values = bolus_times[is_auto], bolus_values[is_auto]

    # Closed-loop basal, expressed as the deviation from this subject's usual
    # delivery.  Only the deviation can move glucose relative to the anchor.
    if BASAL_UNITS in source.columns:
        delivered = pd.to_numeric(source[BASAL_UNITS], errors="coerce").to_numpy(dtype=float)
        reference = (
            pd.to_numeric(source[BASAL_REFERENCE_UNITS], errors="coerce").to_numpy(dtype=float)
            if BASAL_REFERENCE_UNITS in source.columns
            else np.zeros_like(delivered)
        )
        extra = np.nan_to_num(delivered) - np.nan_to_num(reference)
        keep = np.isfinite(extra) & (np.abs(extra) > 1e-9)
        basal_times, basal_extra = source_times[keep], extra[keep]
    else:
        basal_times = np.array([], dtype="datetime64[ns]")
        basal_extra = np.array([], dtype=float)

    window_delta = np.timedelta64(int(selection.post_meal_window_minutes * 60), "s")
    horizon_delta = np.timedelta64(int(ACTION_HORIZON_MINUTES * 60), "s")
    expected_points = selection.post_meal_window_minutes / SAMPLE_MINUTES

    anchors: list[tuple[int, str]] = []
    finite_glucose = np.isfinite(glucose)
    carbs_on_grid = (
        pd.to_numeric(ordered[CARBS], errors="coerce").to_numpy(dtype=float)
        if CARBS in ordered.columns
        else np.full(len(ordered), np.nan)
    )
    meal_mask = (
        np.isfinite(carbs_on_grid)
        & (carbs_on_grid >= selection.min_carb_grams)
        & finite_glucose
    )
    anchors.extend((int(index), "meal") for index in np.flatnonzero(meal_mask))

    if selection.include_correction_windows and user_bolus_times.size:
        # A user bolus with no carbohydrate entered anywhere near it isolates
        # the insulin effect, which is the one piece of evidence that pins
        # insulin_sensitivity independently of carb_sensitivity.
        quiet = np.timedelta64(int(selection.correction_quiet_minutes * 60), "s")
        for dose_time, units in zip(user_bolus_times, user_bolus_values, strict=True):
            if units < selection.min_correction_units:
                continue
            if carb_times.size:
                nearby = (carb_times >= dose_time - quiet) & (
                    carb_times <= dose_time + window_delta
                )
                if nearby.any():
                    continue
            # The dose must land exactly on a sample of *this* trajectory.
            # ``searchsorted`` clamps to 0, so without the equality test any
            # dose predating the trajectory would anchor at its first row --
            # when a whole record is passed as ``history`` for a single day's
            # figure, every earlier bolus in the record piles up there.  The
            # same test also rejects a dose that falls inside a CGM dropout,
            # which would otherwise anchor to a reading hours later.
            index = int(np.searchsorted(times, dose_time, side="left"))
            if index >= len(times) or times[index] != dose_time:
                continue
            if not finite_glucose[index]:
                continue
            anchors.append((index, "correction"))

    if selection.include_quiet_windows:
        stride_rows = max(int(selection.quiet_window_stride_minutes / SAMPLE_MINUTES), 1)
        informative = len(anchors)
        quiet: list[int] = []
        for index in range(0, len(times), stride_rows):
            if not finite_glucose[index]:
                continue
            anchor_time = times[index]
            start = anchor_time - horizon_delta
            end = anchor_time + window_delta
            if carb_times.size and np.any(
                (carb_times >= start) & (carb_times <= end)
            ):
                continue
            if user_bolus_times.size and np.any(
                (user_bolus_times >= start) & (user_bolus_times <= end)
            ):
                continue
            quiet.append(index)
        limit = int(selection.max_quiet_window_ratio * max(informative, 1))
        if len(quiet) > limit > 0:
            # Thin evenly across the record rather than taking a prefix, so
            # the retained windows still span every day and time of day.
            keep = np.linspace(0, len(quiet) - 1, limit).round().astype(int)
            quiet = [quiet[position] for position in dict.fromkeys(keep)]
        anchors.extend((index, "quiet") for index in quiet)

    # The subject's own typical level, which glucose reverts toward.
    reference_glucose = float(np.nanmedian(glucose)) if finite_glucose.any() else np.nan
    half_width = max(int(selection.baseline_median_points) // 2, 0)

    windows: list[ResponseWindow] = []
    for index, kind in sorted(anchors):
        anchor_time = times[index]
        if half_width:
            low = max(index - half_width, 0)
            high = min(index + half_width + 1, len(glucose))
            local = glucose[low:high]
            local = local[np.isfinite(local)]
            baseline = float(np.median(local)) if local.size else glucose[index]
        else:
            baseline = glucose[index]
        if not np.isfinite(baseline):
            continue
        window_end = anchor_time + window_delta
        in_window = (
            (times > anchor_time)
            & (times <= window_end)
            & (days == days[index])
            & finite_glucose
        )
        n_points = int(np.count_nonzero(in_window))
        if n_points < max(3, selection.min_coverage * expected_points):
            continue

        history_start = anchor_time - horizon_delta
        carbs_in, carb_offsets = _slice_events(
            carb_times, carb_values, anchor_time, anchor_time, window_end
        )
        if selection.exclude_overlapping_meals and carbs_in.size > (1 if kind == "meal" else 0):
            continue
        user_in, user_offsets = _slice_events(
            user_bolus_times, user_bolus_values, anchor_time, history_start, window_end
        )
        auto_in, auto_offsets = _slice_events(
            auto_bolus_times, auto_bolus_values, anchor_time, history_start, window_end
        )
        basal_in, basal_offsets = _slice_events(
            basal_times, basal_extra, anchor_time, history_start, window_end
        )
        if selection.basal_bin_minutes > 0 and basal_in.size:
            bin_index = np.round(basal_offsets / selection.basal_bin_minutes)
            unique_bins, inverse = np.unique(bin_index, return_inverse=True)
            basal_in = np.bincount(inverse, weights=basal_in)
            basal_offsets = unique_bins * selection.basal_bin_minutes

        windows.append(
            ResponseWindow(
                anchor_time=pd.Timestamp(anchor_time),
                anchor_kind=kind,
                day=pd.Timestamp(days[index]),
                reference_glucose=reference_glucose,
                elapsed_minutes=(times[in_window] - anchor_time)
                .astype("timedelta64[s]")
                .astype(float)
                / 60.0,
                observed_glucose=glucose[in_window],
                baseline_glucose=float(baseline),
                carb_grams=carbs_in,
                carb_at_anchor_minutes=carb_offsets,
                user_insulin_units=user_in,
                user_insulin_at_anchor_minutes=user_offsets,
                # Closed-loop basal deviation behaves exactly like automatic
                # bolus insulin, so the two share a column and a gain.
                auto_insulin_units=np.concatenate([auto_in, basal_in]),
                auto_insulin_at_anchor_minutes=np.concatenate([auto_offsets, basal_offsets]),
            )
        )
    return windows


# --------------------------------------------------------------------------
# Insulin on board
# --------------------------------------------------------------------------


def add_iob_column(
    data: pd.DataFrame,
    parameters: GlucoseResponseParameters = GlucoseResponseParameters(),
) -> pd.DataFrame:
    """Return a copy of ``data`` with insulin-on-board columns, in units.

    IOB is derived from the same kernel as the glucose prediction -- it is the
    share of each dose that has yet to act, ``1 - response_fraction`` -- so the
    two can no longer disagree.  The previous implementation used a separate
    cubic decay with its own duration parameter.
    """
    if TIME not in data.columns:
        raise ValueError(f"data is missing required column: {TIME}")
    result = data.sort_values(TIME).copy()
    times = result[TIME].to_numpy(dtype="datetime64[ns]")
    bolus_iob = np.zeros(len(result), dtype=float)
    basal_iob = np.zeros(len(result), dtype=float)
    horizon = np.timedelta64(int(ACTION_HORIZON_MINUTES * 60), "s")

    def accumulate(
        dose_times: np.ndarray, doses: np.ndarray, destination: np.ndarray
    ) -> None:
        for dose_time, dose in zip(dose_times, doses, strict=True):
            start = int(np.searchsorted(times, dose_time, side="left"))
            end = int(np.searchsorted(times, dose_time + horizon, side="right"))
            if end <= start:
                continue
            elapsed = (times[start:end] - dose_time).astype(
                "timedelta64[s]"
            ).astype(float) / 60.0
            destination[start:end] += float(dose) * remaining_fraction(
                elapsed - parameters.bolus_delay_minutes,
                parameters.insulin_peak_minutes,
            )

    bolus_times, bolus_values = _event_arrays(result, BOLUS, times)
    accumulate(bolus_times, bolus_values, bolus_iob)
    if BASAL_UNITS in result.columns:
        basal_times, basal_values = _event_arrays(result, BASAL_UNITS, times)
        accumulate(basal_times, basal_values, basal_iob)

    result["IOB_bolus"] = bolus_iob
    result["IOB_basal"] = basal_iob
    result["IOB"] = bolus_iob + basal_iob
    return result


# --------------------------------------------------------------------------
# DataFrame-shaped output for plotting
# --------------------------------------------------------------------------

_PREDICTION_COLUMNS = [
    TIME,
    "anchor_time",
    "meal_time",
    "anchor_kind",
    "baseline_glucose",
    "g_food",
    "g_insulin_user",
    "g_insulin_auto",
    "g_insulin",
    "g_reversion",
    "prediction",
]


def post_meal_model_predictions(
    day: pd.DataFrame,
    parameters: GlucoseResponseParameters = GlucoseResponseParameters(),
    insulin_history: pd.DataFrame | None = None,
    selection: WindowSelection | None = None,
) -> pd.DataFrame:
    """Anchored CBG predictions across one day, as a tidy frame for plotting.

    A thin adapter over :func:`extract_windows` and
    :func:`predict_window_components`; the response equation itself lives in
    one place only.
    """
    if selection is None:
        selection = WindowSelection(
            post_meal_window_minutes=parameters.post_meal_window_minutes
        )
    windows = extract_windows(day, selection, history=insulin_history)
    if not windows:
        return pd.DataFrame(columns=_PREDICTION_COLUMNS)

    frames: list[pd.DataFrame] = []
    for window in windows:
        components = predict_window_components(window, parameters)
        frame = pd.DataFrame(
            {
                TIME: window.anchor_time
                + pd.to_timedelta(window.elapsed_minutes, unit="m"),
                "anchor_time": window.anchor_time,
                "meal_time": window.anchor_time,  # retained for existing callers
                "anchor_kind": window.anchor_kind,
                "baseline_glucose": window.baseline_glucose,
                **components,
            }
        )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)[_PREDICTION_COLUMNS]


def post_meal_prediction_metrics(
    predictions: pd.DataFrame, day: pd.DataFrame
) -> dict[str, float | int]:
    """Pointwise MAE/RMSE of anchored predictions against observed CGM."""
    if predictions.empty:
        return {"n": 0, "mae": float("nan"), "rmse": float("nan")}
    observed = day[[TIME, GLUCOSE]].copy()
    observed[GLUCOSE] = pd.to_numeric(observed[GLUCOSE], errors="coerce")
    comparison = predictions.merge(observed, on=TIME, how="inner").dropna(
        subset=["prediction", GLUCOSE]
    )
    if comparison.empty:
        return {"n": 0, "mae": float("nan"), "rmse": float("nan")}
    error = (comparison["prediction"] - comparison[GLUCOSE]).to_numpy(dtype=float)
    return {
        "n": int(error.size),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
    }
