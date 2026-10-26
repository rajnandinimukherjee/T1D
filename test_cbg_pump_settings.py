"""Tests for the hour-of-day pump-settings derivation.

Two of these carry most of the weight.  ``test_harmonics_zero_reproduces...``
pins the claim the whole module rests on -- that expanding a gain into a
Fourier basis is an exact generalisation, so with no harmonics it must
reproduce the existing subject-level solve coefficient for coefficient.  And
``test_recovers_known_hourly_profile`` generates data from a known
time-varying sensitivity and checks the fit finds it, which is the only test
that can distinguish "produces a plausible-looking curve" from "measures the
thing it claims to measure".

The rest guard the refusal paths, which matter here more than usual: this
module's job is as much to decline to emit a setting as to emit one.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:  # Run under pytest when it is installed, standalone when it is not.
    import pytest
except ImportError:  # pragma: no cover - exercised on a bare interpreter.

    class _Approx:
        """Just enough of ``pytest.approx`` for the comparisons used here."""

        def __init__(self, expected, rel=None, abs=None):
            self.expected = expected
            self.rel = rel
            self.abs = abs

        def __eq__(self, other):
            rtol = self.rel if self.rel is not None else (0.0 if self.abs else 1e-6)
            atol = self.abs if self.abs is not None else 0.0
            return bool(np.allclose(other, self.expected, rtol=rtol, atol=atol))

        def __repr__(self):
            return f"approx({self.expected!r}, rel={self.rel}, abs={self.abs})"

    @contextmanager
    def _raises(expected):
        try:
            yield
        except expected:
            return
        raise AssertionError(f"did not raise {expected.__name__}")

    class _PytestShim:
        approx = staticmethod(_Approx)
        raises = staticmethod(_raises)

    pytest = _PytestShim()  # type: ignore[assignment]

from cbg_model_analysis import (  # noqa: E402
    CARB_RESPONSE_ORDER,
    GlucoseResponseParameters,
    INSULIN_RESPONSE_ORDER,
    ResponseWindow,
    design_columns,
    flatten_windows,
    response_fraction,
)
from cbg_parameter_fitting import PreparedFitData, solve_gains
import cbg_pump_settings as pump
from cbg_pump_settings import (
    CircadianBasis,
    HourlyGains,
    PumpSettingsError,
    circadian_columns,
    dose_clock_hours,
    evaluate_hourly_gains,
    fasting_glucose_drift,
    fasting_sample_mask,
    fit_hourly_gains,
    fit_record_caveats,
    fit_record_gate,
    hour_centres,
    hourly_basal_profile,
    hourly_design,
    hourly_settings_table,
    insulin_dose,
    isf_level_credible,
    peak_to_trough,
    shape_admissibility,
    solve_hourly_coefficients,
)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def make_window(
    anchor_hour: float,
    carbs: float,
    insulin: float,
    *,
    day: int = 0,
    baseline: float = 140.0,
    n_points: int = 48,
    observed: np.ndarray | None = None,
) -> ResponseWindow:
    """One anchored trajectory with a meal and a bolus at the anchor."""
    elapsed = np.arange(1, n_points + 1, dtype=float) * 5.0
    anchor = pd.Timestamp("2024-01-01") + pd.Timedelta(days=day) + pd.Timedelta(
        hours=anchor_hour
    )
    return ResponseWindow(
        anchor_time=anchor,
        anchor_kind="meal",
        day=pd.Timestamp("2024-01-01") + pd.Timedelta(days=day),
        elapsed_minutes=elapsed,
        observed_glucose=(
            observed if observed is not None else np.full(n_points, baseline)
        ),
        baseline_glucose=baseline,
        reference_glucose=150.0,
        carb_grams=np.array([carbs], dtype=float),
        carb_at_anchor_minutes=np.array([0.0], dtype=float),
        user_insulin_units=np.array([insulin], dtype=float),
        user_insulin_at_anchor_minutes=np.array([0.0], dtype=float),
        auto_insulin_units=np.array([], dtype=float),
        auto_insulin_at_anchor_minutes=np.array([], dtype=float),
    )


def make_prepared(windows: list[ResponseWindow], carb_ratio: float | None = 10.0):
    return PreparedFitData(
        flat=flatten_windows(windows),
        selection=pump.WindowSelection() if hasattr(pump, "WindowSelection") else None,
        observed_carb_ratio=carb_ratio,
        total_daily_dose=40.0,
        median_carb_grams=50.0,
        n_days=len({w.day for w in windows}),
    )


DEFAULT_SHAPE = np.array([40.0, 85.0, 150.0])


def gains_from(basis: CircadianBasis, carb: list[float], insulin: list[float]):
    return HourlyGains(
        basis=basis,
        coefficients=np.array(carb + insulin + [0.0, 0.0], dtype=float),
        shrinkage=1.0,
        shape=DEFAULT_SHAPE,
        icr_prior_strength=0.0,
    )


# --------------------------------------------------------------------------
# The basis
# --------------------------------------------------------------------------


def test_basis_is_periodic_across_midnight():
    basis = CircadianBasis(harmonics=2)
    coefficients = np.array([10.0, 2.0, -1.0, 0.5, 0.3])
    at_midnight = basis.evaluate(coefficients, 0.0)
    at_next_midnight = basis.evaluate(coefficients, 24.0)
    assert at_midnight == pytest.approx(at_next_midnight)


def test_constant_term_is_the_daily_mean():
    """Every harmonic integrates to zero over a day, so beta_0 is the mean.

    The ICR prior relies on this: it acts on the constant term alone in order
    to pin the level while leaving the shape free.
    """
    basis = CircadianBasis(harmonics=3)
    coefficients = np.array([7.0, 2.0, -1.0, 0.5, 0.3, -0.8, 1.1])
    dense = np.linspace(0.0, 24.0, 100_000, endpoint=False)
    assert np.mean(basis.evaluate(coefficients, dense)) == pytest.approx(7.0, abs=1e-6)


def test_basis_rejects_absurd_harmonics():
    with pytest.raises(ValueError):
        CircadianBasis(harmonics=12)
    with pytest.raises(ValueError):
        CircadianBasis(harmonics=-1)


# --------------------------------------------------------------------------
# The expansion is an exact generalisation
# --------------------------------------------------------------------------


def test_harmonics_zero_reproduces_the_scalar_design():
    """With no harmonics the expanded design must be the original one.

    This is the load-bearing claim of the module: the hourly gain is a
    generalisation of the scalar gain, not a different model. If this drifts,
    every hourly number stops being comparable with the subject-level fit it
    is supposed to refine.
    """
    windows = [
        make_window(hour, carbs=40.0, insulin=4.0, day=index)
        for index, hour in enumerate([7.5, 12.0, 19.0, 23.5])
    ]
    flat = flatten_windows(windows)
    basis = CircadianBasis(harmonics=0)

    expanded = hourly_design(flat, DEFAULT_SHAPE, basis, use_reversion=True)
    original = design_columns(flat, DEFAULT_SHAPE, True)

    assert expanded.shape == original.shape
    np.testing.assert_allclose(expanded, original, rtol=1e-12, atol=1e-12)


def test_harmonics_zero_reproduces_solve_gains():
    """The closed-form solve must agree with the fitter's, coefficient by
    coefficient, when there is no hour-of-day freedom to exploit."""
    rng = np.random.default_rng(0)
    windows = []
    for index, hour in enumerate([7.0, 9.5, 13.0, 18.0, 21.0, 23.0]):
        observed = 140.0 + rng.normal(0.0, 12.0, size=48).cumsum() / 4.0
        windows.append(
            make_window(hour, 45.0, 4.5, day=index, observed=observed)
        )
    prepared = make_prepared(windows)
    basis = CircadianBasis(harmonics=0)

    mine = solve_hourly_coefficients(
        prepared, DEFAULT_SHAPE, basis, shrinkage=1.0,
        icr_prior_strength=8.0, use_reversion=False,
    )
    theirs = solve_gains(
        prepared, DEFAULT_SHAPE, icr_prior_strength=8.0, use_reversion=False
    )
    np.testing.assert_allclose(mine, theirs, rtol=1e-8, atol=1e-8)


def test_flat_limit_matches_harmonics_zero():
    """Infinite shrinkage must land exactly on the pooled solve.

    The ladder terminates here, so if the flat limit were merely *close* the
    whole selection procedure would rest on an approximation.
    """
    rng = np.random.default_rng(1)
    windows = [
        make_window(
            hour, 50.0, 5.0, day=index,
            observed=150.0 + rng.normal(0.0, 10.0, size=48),
        )
        for index, hour in enumerate([6.0, 11.0, 15.0, 20.0, 22.0])
    ]
    prepared = make_prepared(windows)

    flat_limit = solve_hourly_coefficients(
        prepared, DEFAULT_SHAPE, CircadianBasis(harmonics=2),
        shrinkage=np.inf, icr_prior_strength=8.0, use_reversion=False,
    )
    scalar = solve_gains(
        prepared, DEFAULT_SHAPE, icr_prior_strength=8.0, use_reversion=False
    )

    # Harmonics must be exactly zero, constants must match the scalar solve.
    size = CircadianBasis(harmonics=2).size
    np.testing.assert_allclose(flat_limit[1:size], 0.0, atol=1e-12)
    np.testing.assert_allclose(flat_limit[size + 1 : 2 * size], 0.0, atol=1e-12)
    assert flat_limit[0] == pytest.approx(scalar[0], rel=1e-6)
    assert flat_limit[size] == pytest.approx(scalar[1], rel=1e-6)


def test_dose_hours_wrap_backwards_over_midnight():
    """A dose two hours before a 01:00 anchor happened at 23:00 the day before."""
    window = make_window(1.0, carbs=30.0, insulin=3.0)
    window = ResponseWindow(
        **{
            **window.__dict__,
            "carb_at_anchor_minutes": np.array([120.0]),
        }
    )
    flat = flatten_windows([window])
    hours = dose_clock_hours(flat, flat.carb)
    assert np.allclose(hours, 23.0)


def test_circadian_columns_weight_by_dose_hour():
    """Column k is the scalar column reweighted by phi_k at the dose hour."""
    windows = [make_window(6.0, 40.0, 4.0, day=0), make_window(18.0, 40.0, 4.0, day=1)]
    flat = flatten_windows(windows)
    basis = CircadianBasis(harmonics=1)

    columns = circadian_columns(
        flat, flat.carb, basis, 40.0, CARB_RESPONSE_ORDER
    )
    scalar = flat.carb.column(flat.n_rows, 40.0, CARB_RESPONSE_ORDER, 0.0)

    hours = dose_clock_hours(flat, flat.carb)
    # cos(2*pi*6/24) = 0 and cos(2*pi*18/24) = 0, so the cosine column
    # vanishes while the sine column carries +1 and -1 respectively.
    np.testing.assert_allclose(columns[:, 0], scalar, rtol=1e-12)
    np.testing.assert_allclose(columns[:, 1], 0.0, atol=1e-10)
    expected_sine = scalar * np.where(
        np.repeat([h for h in [6.0, 18.0]], flat.n_rows // 2) < 12.0, 1.0, -1.0
    )
    np.testing.assert_allclose(columns[:, 2], expected_sine, atol=1e-10)
    assert hours.size == flat.n_rows


# --------------------------------------------------------------------------
# Recovery of a known profile
# --------------------------------------------------------------------------


def test_recovers_known_hourly_profile():
    """Generate from a known time-varying ISF and check the fit finds it.

    This is the test that separates measuring from merely curve-fitting. The
    truth is a single daily cycle in insulin sensitivity peaking at midnight
    and troughing at midday, with a constant carbohydrate sensitivity; the
    fit must recover the *shape* -- which hours are most and least sensitive
    -- not merely produce a smooth curve.
    """
    rng = np.random.default_rng(7)
    true_carb = 3.0
    true_insulin_mean = 50.0
    true_amplitude = 15.0  # cos term: peak at hour 0, trough at hour 12

    windows: list[ResponseWindow] = []
    for day in range(60):
        for hour in (7.0, 12.0, 18.0, 22.0):
            carbs = float(rng.uniform(30.0, 70.0))
            # Deliberately NOT proportional to carbs, so the two gains are
            # separable; the real data's proportionality is the thing that
            # makes this hard, and is covered by the prior, not by this test.
            insulin = float(rng.uniform(1.0, 8.0))
            template = make_window(hour, carbs, insulin, day=day)
            flat_one = flatten_windows([template])
            carb_col = flat_one.carb.column(
                flat_one.n_rows, 40.0, CARB_RESPONSE_ORDER, 0.0
            )
            insulin_col = flat_one.user_insulin.column(
                flat_one.n_rows, 85.0, INSULIN_RESPONSE_ORDER, 0.0
            )
            isf = true_insulin_mean + true_amplitude * np.cos(
                2.0 * np.pi * hour / 24.0
            )
            observed = (
                template.baseline_glucose
                + true_carb * carb_col
                - isf * insulin_col
                + rng.normal(0.0, 3.0, size=template.n_points)
            )
            windows.append(
                make_window(hour, carbs, insulin, day=day, observed=observed)
            )

    prepared = make_prepared(windows, carb_ratio=None)  # no prior: pure evidence
    parameters = GlucoseResponseParameters(
        food_peak_minutes=40.0, insulin_peak_minutes=85.0
    )
    gains, diagnostics = fit_hourly_gains(
        prepared,
        parameters,
        basis=CircadianBasis(harmonics=1),
        icr_prior_strength=0.0,
        use_reversion=False,
    )

    centres = hour_centres()
    recovered = gains.insulin_sensitivity(centres)
    truth = true_insulin_mean + true_amplitude * np.cos(2.0 * np.pi * centres / 24.0)

    assert gains.mean_insulin_sensitivity == pytest.approx(true_insulin_mean, rel=0.15)
    assert gains.mean_carb_sensitivity == pytest.approx(true_carb, rel=0.2)
    # The shape, which is the claim: most sensitive near midnight, least near
    # midday, and tracking the truth hour by hour.
    assert int(np.argmax(recovered)) in {23, 0, 1}
    assert int(np.argmin(recovered)) in {11, 12, 13}
    assert np.corrcoef(recovered, truth)[0, 1] > 0.95
    assert not diagnostics["shrinkage_is_flat_limit"]


def test_flat_truth_collapses_to_a_flat_profile():
    """With no diurnal signal, held-out selection should keep the flat fit.

    "This subject's data do not support a time-varying setting" has to be a
    reachable answer, or the module would always manufacture structure.
    """
    rng = np.random.default_rng(11)
    windows: list[ResponseWindow] = []
    for day in range(40):
        for hour in (8.0, 13.0, 19.0):
            carbs = float(rng.uniform(30.0, 70.0))
            insulin = float(rng.uniform(1.0, 8.0))
            template = make_window(hour, carbs, insulin, day=day)
            flat_one = flatten_windows([template])
            carb_col = flat_one.carb.column(
                flat_one.n_rows, 40.0, CARB_RESPONSE_ORDER, 0.0
            )
            insulin_col = flat_one.user_insulin.column(
                flat_one.n_rows, 85.0, INSULIN_RESPONSE_ORDER, 0.0
            )
            observed = (
                template.baseline_glucose
                + 3.0 * carb_col
                - 45.0 * insulin_col
                + rng.normal(0.0, 18.0, size=template.n_points)
            )
            windows.append(
                make_window(hour, carbs, insulin, day=day, observed=observed)
            )

    prepared = make_prepared(windows, carb_ratio=None)
    gains, _ = fit_hourly_gains(
        prepared,
        GlucoseResponseParameters(food_peak_minutes=40.0, insulin_peak_minutes=85.0),
        basis=CircadianBasis(harmonics=2),
        icr_prior_strength=0.0,
        use_reversion=False,
    )
    swing = peak_to_trough(gains)["insulin"]
    assert swing < 1.6, f"manufactured a {swing:.2f}-fold swing from pure noise"


# --------------------------------------------------------------------------
# Admissibility, credibility and refusal
# --------------------------------------------------------------------------


def test_negative_sensitivity_is_inadmissible():
    basis = CircadianBasis(harmonics=1)
    # A cosine amplitude larger than the mean must dip below zero.
    gains = gains_from(basis, [3.0, 5.0, 0.0], [50.0, 0.0, 0.0])
    problems = shape_admissibility(gains)
    assert problems and "carbohydrate sensitivity falls below" in problems[0]


def test_excessive_swing_is_inadmissible():
    basis = CircadianBasis(harmonics=1)
    # ISF from 10 to 90: a nine-fold swing, far beyond physiology.
    gains = gains_from(basis, [3.0, 0.0, 0.0], [50.0, 40.0, 0.0])
    problems = shape_admissibility(gains)
    assert any("swings" in problem for problem in problems)
    # The cap is configurable, and lifting it must let the profile through.
    assert shape_admissibility(gains, max_peak_to_trough=np.inf) == []


def test_low_isf_is_not_credible_but_the_ratio_survives():
    """The asymmetry the module is built around.

    When both gains collapse along the collinear ridge the ISF becomes
    unusable while their ratio stays sane, so the correction factor must be
    withheld and the carbohydrate ratio must not be.
    """
    basis = CircadianBasis(harmonics=0)
    gains = gains_from(basis, [0.48], [1.7])  # subject 14's fitted values
    assert shape_admissibility(gains) == []  # the shape is fine
    reason = isf_level_credible(gains)
    assert reason is not None and "correction factor" in reason

    table = hourly_settings_table(gains, correction_factor_withheld=reason)
    assert all(row["correction_factor_units_per_mg_dl"] is None for row in table)
    assert all(row["icr_grams_per_unit"] is not None for row in table)
    assert all(row["insulin_sensitivity_is_credible"] is False for row in table)
    # ISF 1.7 / CSF 0.48 is about 3.5 g/U -- implausible as a setting but a
    # finite, reportable number, which is the point.
    assert table[0]["icr_grams_per_unit"] == pytest.approx(3.54, abs=0.05)


def test_credible_isf_emits_a_correction_factor():
    basis = CircadianBasis(harmonics=0)
    gains = gains_from(basis, [3.0], [50.0])
    assert isf_level_credible(gains) is None
    table = hourly_settings_table(gains)
    # Values are rounded for readability in the JSON, so compare at that
    # precision rather than to machine epsilon.
    assert table[0]["correction_factor_units_per_mg_dl"] == pytest.approx(0.02, abs=1e-6)
    assert table[0]["icr_grams_per_unit"] == pytest.approx(50.0 / 3.0, abs=1e-3)
    assert table[0]["icr_units_per_gram"] == pytest.approx(3.0 / 50.0, abs=1e-6)


def test_zero_isf_is_caught_as_a_level_failure_and_emits_no_infinities():
    """Subject 23's shape: both gains pinned to zero by the pooled fit.

    A zero ISF is the single most dangerous value to carry forward, because
    everything downstream divides into it. It must be caught as a level
    failure and must not propagate as an infinity or a NaN -- in particular
    not into the JSON, where a bare NaN is not valid and strict parsers
    reject the whole file.
    """
    gains = gains_from(CircadianBasis(harmonics=0), [0.0], [0.0])

    assert shape_admissibility(gains)  # non-positive everywhere
    reason = isf_level_credible(gains)
    assert reason is not None and "0.0" in reason
    assert not np.isfinite(peak_to_trough(gains)["insulin"])

    row = hourly_settings_table(gains, correction_factor_withheld=reason)[0]
    assert row["correction_factor_units_per_mg_dl"] is None
    assert row["icr_units_per_gram"] is None
    assert row["insulin_sensitivity_relative_to_daily_mean"] is None
    assert not [
        key
        for key, value in row.items()
        if isinstance(value, float) and not np.isfinite(value)
    ]
    # The whole table must survive a strict JSON round trip.
    text = json.dumps(hourly_settings_table(gains, correction_factor_withheld=reason))
    json.loads(
        text,
        parse_constant=lambda c: (_ for _ in ()).throw(
            AssertionError(f"emitted bare {c}, which is not valid JSON")
        ),
    )


def test_a_principal_gain_pinned_to_a_bound_is_refused():
    """Subject 23 names only carb_sensitivity as unidentified, but its
    insulin_sensitivity is zero and pinned too. The bounds check catches what
    the unidentified list misses."""
    record = {
        "fit_status": "success",
        "unidentified_parameters": [],
        "holdout": {"test": {"skill_vs_flat": 0.2}},
        "identifiability": {
            "parameters_at_bounds": ["carb_sensitivity", "insulin_sensitivity"]
        },
    }
    reasons = fit_record_gate(record)
    assert reasons and "pinned" in reasons[0]


def test_nuisance_problems_are_caveats_not_refusals():
    """Subjects 10 and 15: partially identified, nothing named, and bounds
    hits only on a shape and the closed-loop gain.

    Refusing these would discard two of the best-covered subjects in the
    cohort over parameters this stage does not re-solve. They must pass the
    gate and carry a stated caveat instead.
    """
    record = {
        "fit_status": "partially_identified",
        "unidentified_parameters": [],
        "holdout": {"test": {"skill_vs_flat": 0.27}},
        "identifiability": {
            "parameters_at_bounds": ["food_peak_minutes", "insulin_sensitivity_auto"]
        },
    }
    assert fit_record_gate(record) == []
    caveats = fit_record_caveats(record)
    assert any("partially identified" in c for c in caveats)
    assert any("food_peak_minutes" in c for c in caveats)
    # A clean fit earns no caveats at all.
    assert fit_record_caveats(
        {
            "fit_status": "success",
            "unidentified_parameters": [],
            "identifiability": {"parameters_at_bounds": []},
        }
    ) == []


def test_gain_caveats_are_consumed_rather_than_re_derived():
    """The fitter's per-gain caveats are authoritative and quoted verbatim.

    For subject 23 the fitter reports that the unconstrained insulin
    sensitivity was -5.77 before clipping -- insulin apparently RAISING
    glucose. That is a far stronger signal than the bare fact that the gain
    sits on a bound, and it is not recoverable from the clipped 0.0 at all,
    so it must block and the reason must survive into the refusal.
    """
    record = {
        "fit_status": "partially_identified",
        "unidentified_parameters": [],
        "holdout": {"test": {"skill_vs_flat": 0.2}},
        "gain_caveats": {
            "insulin_sensitivity": (
                "unconstrained estimate is -5.77, clipped to its bound"
            )
        },
    }
    reasons = fit_record_gate(record)
    assert reasons, "a flagged principal gain must block"
    assert "-5.77" in reasons[0], "the fitter's reason must survive verbatim"

    # A caveat on a gain this stage does not re-solve is reported, not fatal.
    nuisance = {
        "fit_status": "partially_identified",
        "unidentified_parameters": [],
        "holdout": {"test": {"skill_vs_flat": 0.27}},
        "gain_caveats": {
            "insulin_sensitivity_auto": "pinned at a bound, so it is a constraint"
        },
    }
    assert fit_record_gate(nuisance) == []
    caveats = fit_record_caveats(nuisance)
    assert any("insulin_sensitivity_auto" in c and "pinned" in c for c in caveats)
    # The fitter's wording is used, not a paraphrase, and not duplicated by a
    # second generic "partially identified" line.
    assert len(caveats) == 1


def test_an_unrecognised_fit_status_is_refused():
    """A future fitter inventing a status must not be silently trusted."""
    assert fit_record_gate(
        {"fit_status": "experimental", "holdout": {"test": {"skill_vs_flat": 0.3}}}
    )


def test_fit_record_gate():
    """Each disqualification the gate is responsible for, and one clean pass."""
    cases = [
        ("clean fit", {"fit_status": "success", "holdout": {"test": {"skill_vs_flat": 0.2}}}, False),
        (
            "partially identified, principal gains sound",
            {"fit_status": "partially_identified", "holdout": {"test": {"skill_vs_flat": 0.2}}},
            False,
        ),
        (
            "unidentified gain",
            {
                "fit_status": "success",
                "unidentified_parameters": ["carb_sensitivity"],
                "holdout": {"test": {"skill_vs_flat": 0.2}},
            },
            True,
        ),
        (
            "does not generalise",
            {"fit_status": "success", "holdout": {"test": {"skill_vs_flat": -0.089}}},
            True,
        ),
    ]
    for label, record, expected in cases:
        assert bool(fit_record_gate(record)) is expected, label


def test_unusable_pooled_fit_is_refused_not_papered_over():
    """A subject whose gains are zero everywhere must raise, not return zeros."""
    windows = [
        make_window(hour, 40.0, 4.0, day=index, observed=np.full(48, 140.0))
        for index, hour in enumerate([8.0, 14.0, 20.0])
    ]
    prepared = make_prepared(windows, carb_ratio=None)
    with pytest.raises(PumpSettingsError):
        fit_hourly_gains(
            prepared,
            GlucoseResponseParameters(),
            basis=CircadianBasis(harmonics=1),
            icr_prior_strength=0.0,
            use_reversion=False,
        )


# --------------------------------------------------------------------------
# Fasting segments and the basal profile
# --------------------------------------------------------------------------


def make_record(hours: float = 72.0, step_minutes: int = 5) -> pd.DataFrame:
    n = int(hours * 60 / step_minutes)
    times = pd.date_range("2024-03-01", periods=n, freq=f"{step_minutes}min")
    return pd.DataFrame(
        {
            "EventDateTime": times,
            "CGM": np.full(n, 120.0),
            "CarbSize": np.zeros(n),
            "TotalBolusInsulinDelivered": np.zeros(n),
            "bolus_is_automatic": np.zeros(n, dtype=bool),
            "basal_rate_units_per_hour": np.full(n, 0.8),
        }
    )


def test_fasting_mask_excludes_meals_and_user_boluses():
    data = make_record()
    meal_at = 200
    data.loc[meal_at, "CarbSize"] = 60.0

    mask = fasting_sample_mask(data, lookback_minutes=240.0, lookahead_minutes=60.0)
    # A sample is fasting when no meal falls in [t - 240 min, t + 60 min].
    # So the disqualified span runs from 60 minutes BEFORE the meal (the meal
    # is then just inside that sample's lookahead) to 240 minutes AFTER it
    # (the meal is then at the far edge of its lookback).
    assert not mask[meal_at]
    assert not mask[meal_at - 12]   # 60 min before the meal: meal is at +60
    assert not mask[meal_at + 6]    # 30 min after: meal is well within lookback
    assert not mask[meal_at + 20]   # 100 min after: still inside the lookback
    assert mask[meal_at - 60]       # 300 min before: meal is beyond lookahead
    assert mask[meal_at + 60]       # 300 min after: meal is beyond lookback


def test_fasting_mask_keeps_automatic_boluses():
    """Closed-loop delivery is what the basal estimate measures, not a
    disqualification."""
    data = make_record()
    data.loc[200, "TotalBolusInsulinDelivered"] = 1.2
    data.loc[200, "bolus_is_automatic"] = True
    assert fasting_sample_mask(data)[200]

    data.loc[200, "bolus_is_automatic"] = False
    assert not fasting_sample_mask(data)[200]


def test_drift_recovers_a_known_slope():
    data = make_record(hours=24.0)
    # +12 mg/dL per hour, exactly.
    minutes = np.arange(len(data)) * 5.0
    data["CGM"] = 100.0 + 12.0 * minutes / 60.0

    fasting = fasting_sample_mask(data)
    drift = fasting_glucose_drift(data, fasting)
    assert np.nanmedian(drift) == pytest.approx(12.0, abs=1e-6)


def test_drift_is_not_measured_across_a_gap():
    data = make_record(hours=12.0)
    # Drop an hour in the middle; no slope may span the hole.
    keep = ~((np.arange(len(data)) >= 60) & (np.arange(len(data)) < 72))
    data = data[keep].reset_index(drop=True)
    drift = fasting_glucose_drift(data, fasting_sample_mask(data))
    assert np.isnan(drift[59])


def test_basal_adds_drift_correction_in_the_right_direction():
    """Rising glucose during fasting must raise the basal rate."""
    data = make_record(hours=48.0)
    minutes = np.arange(len(data)) * 5.0
    data["CGM"] = 100.0 + 5.0 * (minutes / 60.0)  # +5 mg/dL/h

    isf = np.full(24, 50.0)
    profile = hourly_basal_profile(data, isf, min_samples=6)
    covered = [row for row in profile if row["basal_units_per_hour"] is not None]
    assert covered, "no hour had enough fasting samples"
    row = covered[0]
    # 5 mg/dL/h over an ISF of 50 is 0.1 U/h on top of the delivered 0.8.
    assert row["drift_adjustment_units_per_hour"] == pytest.approx(0.1, abs=0.01)
    assert row["basal_units_per_hour"] == pytest.approx(0.9, abs=0.01)


def test_basal_drift_correction_is_clipped():
    data = make_record(hours=48.0)
    minutes = np.arange(len(data)) * 5.0
    data["CGM"] = 100.0 + 90.0 * (minutes / 60.0)  # absurd, as an artefact would be

    profile = hourly_basal_profile(
        data, np.full(24, 50.0), min_samples=6, max_drift_adjustment=0.3
    )
    covered = [r for r in profile if r["basal_units_per_hour"] is not None]
    assert all(
        r["drift_adjustment_units_per_hour"] <= 0.3 + 1e-9 for r in covered
    )


def test_basal_drift_suppressed_when_isf_not_credible():
    data = make_record(hours=48.0)
    minutes = np.arange(len(data)) * 5.0
    data["CGM"] = 100.0 + 5.0 * (minutes / 60.0)

    profile = hourly_basal_profile(
        data, np.full(24, 50.0), min_samples=6, apply_drift_adjustment=False
    )
    covered = [r for r in profile if r["basal_units_per_hour"] is not None]
    assert covered
    assert all(r["drift_adjustment_units_per_hour"] == 0.0 for r in covered)
    assert all("drift_adjustment_suppressed" in r for r in covered)
    assert all(r["basal_units_per_hour"] == pytest.approx(0.8) for r in covered)


def test_sparse_hours_report_none_with_a_reason():
    data = make_record(hours=3.0)  # only hours 0-2 have any samples at all
    profile = hourly_basal_profile(data, np.full(24, 50.0), min_samples=12)
    empty = [row for row in profile if row["n_fasting_samples"] == 0]
    assert empty
    for row in empty:
        assert row["basal_units_per_hour"] is None
        assert row["reason"]


def test_basal_includes_automatic_boluses_as_a_rate():
    data = make_record(hours=24.0)
    # One unit delivered automatically in hour 3, which holds 12 samples
    # (one hour of fasting time), so it contributes 1.0 U/h.
    index = int(3 * 60 / 5) + 1
    data.loc[index, "TotalBolusInsulinDelivered"] = 1.0
    data.loc[index, "bolus_is_automatic"] = True

    profile = hourly_basal_profile(
        data, np.full(24, 50.0), min_samples=6, apply_drift_adjustment=False
    )
    assert profile[3]["automatic_bolus_units_per_hour"] == pytest.approx(1.0, abs=0.01)
    assert profile[3]["basal_units_per_hour"] == pytest.approx(1.8, abs=0.01)


# --------------------------------------------------------------------------
# The dosing formula
# --------------------------------------------------------------------------


def test_insulin_dose_matches_the_pump_formula():
    # glucose 200, target 110, ISF 45 -> CF = 1/45; 60 g at ICR 10 g/U.
    dose = insulin_dose(
        glucose_mg_dl=200.0,
        carb_grams=60.0,
        insulin_on_board_units=0.0,
        correction_factor_units_per_mg_dl=1.0 / 45.0,
        icr_units_per_gram=1.0 / 10.0,
        target_glucose_mg_dl=110.0,
    )
    assert dose == pytest.approx(90.0 / 45.0 + 6.0)


def test_insulin_on_board_is_subtracted_and_the_dose_cannot_go_negative():
    common = dict(
        glucose_mg_dl=120.0,
        carb_grams=0.0,
        correction_factor_units_per_mg_dl=1.0 / 50.0,
        icr_units_per_gram=0.1,
        target_glucose_mg_dl=110.0,
    )
    assert insulin_dose(insulin_on_board_units=0.1, **common) == pytest.approx(0.1)
    assert insulin_dose(insulin_on_board_units=5.0, **common) == 0.0


def test_a_low_isf_would_produce_a_dangerous_dose():
    """Why the correction factor is withheld, stated as a test.

    Subject 14's fitted ISF of 1.7 mg/dL/U implies a correction factor that
    would call for tens of units to correct a routine high. The module must
    never emit this number; this test documents the magnitude of what is
    being prevented.
    """
    dangerous = insulin_dose(
        glucose_mg_dl=200.0,
        carb_grams=0.0,
        insulin_on_board_units=0.0,
        correction_factor_units_per_mg_dl=1.0 / 1.7,
        icr_units_per_gram=0.0,
        target_glucose_mg_dl=110.0,
    )
    assert dangerous > 50.0


# --------------------------------------------------------------------------
# The assembled record
# --------------------------------------------------------------------------


def test_evaluate_hourly_gains_reports_skill_against_flat():
    """Zero gains must score exactly zero skill: they *are* the flat line."""
    rng = np.random.default_rng(3)
    windows = [
        make_window(
            h, 40.0, 4.0, day=i,
            observed=140.0 + rng.normal(0.0, 20.0, size=48),
        )
        for i, h in enumerate([8.0, 16.0])
    ]
    prepared = make_prepared(windows)
    gains = gains_from(CircadianBasis(harmonics=0), [0.0], [0.0])
    scored = evaluate_hourly_gains(prepared, gains, use_reversion=False)
    assert scored["rmse_flat"] > 0
    assert scored["rmse"] == pytest.approx(scored["rmse_flat"])
    assert scored["skill_vs_flat"] == pytest.approx(0.0, abs=1e-12)


def test_settings_table_is_json_serialisable_and_complete():
    gains = gains_from(CircadianBasis(harmonics=1), [3.0, 0.2, 0.0], [50.0, 5.0, 0.0])
    table = hourly_settings_table(gains)
    assert len(table) == 24
    assert [row["hour"] for row in table] == list(range(24))
    json.dumps(table)  # must not raise


# --------------------------------------------------------------------------
# Standalone runner, so the suite works without pytest installed
# --------------------------------------------------------------------------


def main() -> int:
    tests = [
        (name, value)
        for name, value in sorted(globals().items())
        if name.startswith("test_") and callable(value)
    ]
    failures = 0
    for name, test in tests:
        try:
            test()
        except Exception as error:  # noqa: BLE001 - this is the test runner
            failures += 1
            print(f"FAIL {name}: {type(error).__name__}: {error}")
        else:
            print(f"ok   {name}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
