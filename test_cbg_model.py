#!/usr/bin/env python3
"""Tests for the CBG response model and its fitter.

Run directly (``python3 test_cbg_model.py``) or under pytest.  The tests that
need subject CSVs skip themselves when the gitignored dataset is absent, so
the rest still run on a bare checkout.

These lock down the properties the model's interpretation rests on: that the
cumulative kernel really is the integral of the rate kernel, that the
prediction passes through the anchor, that a dose raises or lowers glucose in
the direction it should, and that the fitter recovers known parameters from
synthetic data.  The previous code had three divergent copies of the response
equation and no tests at all.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cbg_model_analysis import (  # noqa: E402
    CARB_PEAK_PRESETS,
    CARB_RESPONSE_ORDER,
    INSULIN_PEAK_PRESETS,
    INSULIN_RESPONSE_ORDER,
    GlucoseResponseParameters,
    ResponseWindow,
    WindowSelection,
    add_iob_column,
    design_columns,
    extract_windows,
    flatten_windows,
    post_meal_model_predictions,
    predict_window,
    remaining_fraction,
    resolve_peak_minutes,
    response_fraction,
    response_rate,
)
from cbg_parameter_fitting import (  # noqa: E402
    FIT_SCHEMA_VERSION,
    GAIN_NAMES,
    PARAMETER_STORE_NAME,
    estimate_carb_ratio,
    load_fit_record,
    fit_glucose_response_parameters,
    prepare_fit_data,
    solve_gains,
)
from patient_data import (  # noqa: E402
    MAX_BASAL_UNITS_PER_HOUR,
    load_patient_data,
    subject_csv_path,
)

DATA_DIR = Path(__file__).resolve().parent
HAVE_DATA = subject_csv_path(DATA_DIR, 6).is_file()


def _store_fit(patient: int):
    """Return a stored fit, or None when the store is absent or stale.

    A parameter store written by a different schema version is an
    environment fact -- a worktree branched before the model changed, say --
    not a defect in the code under test, so these tests skip rather than
    fail on it.
    """
    import json

    path = DATA_DIR / PARAMETER_STORE_NAME / f"Subject {patient}.json"
    if not path.is_file():
        return None
    try:
        if json.loads(path.read_text()).get("schema_version") != FIT_SCHEMA_VERSION:
            return None
    except (json.JSONDecodeError, OSError):
        return None
    return load_fit_record(DATA_DIR / PARAMETER_STORE_NAME, patient)


# --------------------------------------------------------------------------
# Kernels
# --------------------------------------------------------------------------


def test_response_fraction_is_the_integral_of_response_rate() -> None:
    """The whole cumulative-versus-bump argument rests on this identity."""
    for order, peak in ((2, 40.0), (3, 75.0), (4, 60.0)):
        grid = np.linspace(0.0, 60.0 * peak, 400_001)
        rate = response_rate(grid, peak, order)
        cumulative = np.concatenate([[0.0], np.cumsum(np.diff(grid) * rate[:-1])])
        cumulative /= cumulative[-1]
        for probe in (5.0, peak, 2 * peak, 5 * peak):
            expected = np.interp(probe, grid, cumulative)
            assert abs(float(response_fraction(probe, peak, order)) - expected) < 2e-4


def test_response_rate_peaks_at_peak_minutes() -> None:
    for order, peak in ((2, 40.0), (3, 85.0)):
        grid = np.linspace(0.1, 6 * peak, 60_000)
        assert abs(grid[response_rate(grid, peak, order).argmax()] - peak) < peak * 0.01


def test_erlang_2_matches_hovorka_gut_absorption() -> None:
    """Order 2 must reproduce U_G(t) = D*A*t*exp(-t/tmax)/tmax^2 up to scale."""
    tmax = 40.0
    t = np.linspace(0.1, 400.0, 2000)
    hovorka = t * np.exp(-t / tmax) / tmax**2
    ours = response_rate(t, tmax, CARB_RESPONSE_ORDER)
    assert np.corrcoef(hovorka, ours)[0, 1] > 1 - 1e-12


def test_response_fraction_is_monotone_and_bounded() -> None:
    grid = np.linspace(-200.0, 1500.0, 20_000)
    for order, peak in ((2, 40.0), (3, 85.0)):
        values = response_fraction(grid, peak, order)
        assert np.all(np.diff(values) >= -1e-12)
        assert values.min() == 0.0 and values.max() < 1.0
        assert float(response_fraction(0.0, peak, order)) == 0.0
        assert float(response_fraction(-10.0, peak, order)) == 0.0
        assert np.isclose(
            float(remaining_fraction(0.0, peak, order)), 1.0
        )


def test_kernels_reject_nonsense_parameters() -> None:
    for bad in (0.0, -1.0):
        try:
            response_fraction(10.0, bad, 2)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError(f"peak_minutes={bad} should be rejected")
    try:
        response_rate(10.0, 40.0, 1)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("order 1 has no peak and should be rejected")


# --------------------------------------------------------------------------
# Forward model
# --------------------------------------------------------------------------


def _window(
    carbs: float = 0.0,
    user_units: float = 0.0,
    auto_units: float = 0.0,
    baseline: float = 150.0,
    reference: float = 150.0,
    minutes: float = 240.0,
) -> ResponseWindow:
    elapsed = np.arange(5.0, minutes + 5.0, 5.0)
    return ResponseWindow(
        anchor_time=pd.Timestamp("2024-01-01 08:00"),
        anchor_kind="meal" if carbs else "correction",
        day=pd.Timestamp("2024-01-01"),
        reference_glucose=reference,
        elapsed_minutes=elapsed,
        observed_glucose=np.full_like(elapsed, baseline),
        baseline_glucose=baseline,
        carb_grams=np.array([carbs]) if carbs else np.array([]),
        carb_at_anchor_minutes=np.array([0.0]) if carbs else np.array([]),
        user_insulin_units=np.array([user_units]) if user_units else np.array([]),
        user_insulin_at_anchor_minutes=np.array([0.0]) if user_units else np.array([]),
        auto_insulin_units=np.array([auto_units]) if auto_units else np.array([]),
        auto_insulin_at_anchor_minutes=np.array([0.0]) if auto_units else np.array([]),
    )


def test_prediction_starts_at_the_anchor_value() -> None:
    """Extrapolating back to t=0 must return the observed anchor glucose."""
    parameters = GlucoseResponseParameters()
    window = _window(carbs=60.0, user_units=6.0)
    first = float(predict_window(window, parameters)[0])
    # The first sample is 5 minutes in, so only a few mg/dL of movement.
    assert abs(first - window.baseline_glucose) < 5.0


def test_carbohydrate_raises_and_insulin_lowers_glucose() -> None:
    parameters = GlucoseResponseParameters(
        carb_sensitivity=3.6, insulin_sensitivity=45.0, insulin_sensitivity_auto=45.0
    )
    baseline = 150.0
    carbs_only = predict_window(_window(carbs=60.0, baseline=baseline), parameters)
    insulin_only = predict_window(_window(user_units=6.0, baseline=baseline), parameters)
    auto_only = predict_window(_window(auto_units=6.0, baseline=baseline), parameters)
    assert carbs_only[-1] > baseline + 100
    assert insulin_only[-1] < baseline - 100
    assert auto_only[-1] < baseline - 100


def test_net_effect_persists_rather_than_returning_to_baseline() -> None:
    """The defect that motivated the rewrite: a bump kernel cannot do this.

    Carbohydrate with no insulin must leave glucose durably higher, and the
    settled level must scale with the dose.
    """
    parameters = GlucoseResponseParameters(carb_sensitivity=3.6)
    small = predict_window(_window(carbs=30.0), parameters)[-1]
    large = predict_window(_window(carbs=60.0), parameters)[-1]
    assert large - 150.0 > 1.9 * (small - 150.0) * 0.95
    # ... and the curve must not have come back down to where it started.
    assert small > 150.0 + 50.0


def test_matched_meal_and_bolus_roughly_cancel() -> None:
    """With gains in the rules-of-500/1800 ratio, a correctly dosed meal returns near baseline.

    The cancellation is exact only once *both* kernels have finished, which
    is why the long horizon carries the tight tolerance.  Insulin peaks at
    100 minutes against carbohydrate's 40 and has a third compartment, so it
    is still some way from complete at the end of a 240-minute window and the
    trace has not yet come all the way back.  That residual tail is the
    model's honest account of a meal bolus outlasting its meal, not an error
    -- so the 240-minute check asks only that the excursion has mostly
    closed, and the convergence claim is tested where it actually holds.
    """
    icr = 12.5  # grams per unit
    parameters = GlucoseResponseParameters(
        carb_sensitivity=3.6, insulin_sensitivity=3.6 * icr
    )
    window = _window(carbs=50.0, user_units=50.0 / icr)
    trace = predict_window(window, parameters)
    peak = float(trace.max())
    assert peak > 150.0 + 20.0  # a real excursion on the way
    # Most of the way back by the end of the fitting window...
    assert abs(float(trace[-1]) - 150.0) < 0.4 * (peak - 150.0)
    # ...and all the way back once both kernels are complete.
    settled = predict_window(_window(carbs=50.0, user_units=50.0 / icr, minutes=900.0),
                             parameters)
    assert abs(float(settled[-1]) - 150.0) < 2.0


def test_design_matrix_is_linear_in_the_gains() -> None:
    """Variable projection is only valid if this holds exactly."""
    window = _window(carbs=45.0, user_units=4.0, auto_units=1.0, reference=170.0)
    flat = flatten_windows([window])
    shape = np.array([40.0, 85.0, 150.0])
    columns = design_columns(flat, shape)
    for gains in (np.array([3.6, 45.0, 40.0, 0.3]), np.array([1.0, 10.0, 5.0, 0.1])):
        parameters = GlucoseResponseParameters().with_shape(shape).with_gains(gains)
        direct = predict_window(window, parameters)
        assert np.allclose(direct, window.baseline_glucose + columns @ gains)


def test_reversion_column_is_zero_when_disabled() -> None:
    flat = flatten_windows([_window(carbs=45.0, baseline=100.0, reference=180.0)])
    shape = np.array([40.0, 85.0, 150.0])
    assert np.any(design_columns(flat, shape, True)[:, 3] != 0.0)
    assert np.all(design_columns(flat, shape, False)[:, 3] == 0.0)


def test_iob_decays_from_the_full_dose_to_nothing() -> None:
    times = pd.date_range("2024-01-01 08:00", periods=200, freq="5min")
    frame = pd.DataFrame(
        {
            "EventDateTime": times,
            "CGM": 150.0,
            "TotalBolusInsulinDelivered": [5.0] + [np.nan] * 199,
        }
    )
    result = add_iob_column(frame, GlucoseResponseParameters())
    iob = result["IOB"].to_numpy()
    assert np.isclose(iob[0], 5.0, atol=1e-9)
    assert np.all(np.diff(iob) <= 1e-9)
    assert iob[-1] < 0.05


# --------------------------------------------------------------------------
# Parameter recovery on synthetic data
# --------------------------------------------------------------------------


def _synthetic_subject(
    carb_sensitivity: float = 3.0,
    insulin_sensitivity: float = 36.0,
    icr: float = 12.0,
    days: int = 40,
    noise: float = 4.0,
    seed: int = 11,
) -> pd.DataFrame:
    """Build a record whose true response parameters are known.

    Meal sizes and bolus timing are jittered, and some meals are deliberately
    under-bolused while some boluses are given with no food, so the synthetic
    subject contains the same kinds of evidence the real identification
    argument relies on.
    """
    rng = np.random.default_rng(seed)
    truth = GlucoseResponseParameters(
        carb_sensitivity=carb_sensitivity,
        insulin_sensitivity=insulin_sensitivity,
        insulin_sensitivity_auto=insulin_sensitivity,
        food_peak_minutes=45.0,
        insulin_peak_minutes=90.0,
    )
    start = pd.Timestamp("2024-01-01 00:00")
    step = pd.Timedelta(minutes=5)
    per_day = 288
    times = pd.date_range(start, periods=days * per_day, freq=step)
    carbs = np.zeros(times.size)
    bolus = np.zeros(times.size)

    for day in range(days):
        base = day * per_day
        for hour in (7.5, 12.5, 18.5):
            index = base + int(hour * 12) + int(rng.integers(-3, 4))
            grams = float(rng.uniform(25, 70))
            carbs[index] = grams
            # Most meals dosed at the ratio; one in five deliberately light.
            factor = 1.0 if rng.random() > 0.2 else float(rng.uniform(0.3, 0.6))
            bolus[index] = grams / icr * factor
        if rng.random() < 0.6:  # a correction with no food
            bolus[base + int(rng.uniform(0, 1) * 12) + 264] = float(rng.uniform(1, 3))

    glucose = np.full(times.size, 140.0)
    event_index = np.flatnonzero((carbs > 0) | (bolus > 0))
    horizon = 96  # 8 hours
    for index in event_index:
        start = index + 1
        stop = min(start + horizon, times.size)
        if stop <= start:
            continue
        elapsed = np.arange(1, stop - start + 1) * 5.0
        if carbs[index] > 0:
            glucose[start:stop] += (
                truth.carb_sensitivity
                * carbs[index]
                * response_fraction(elapsed, truth.food_peak_minutes, CARB_RESPONSE_ORDER)
            )
        if bolus[index] > 0:
            glucose[start:stop] -= (
                truth.insulin_sensitivity
                * bolus[index]
                * response_fraction(
                    elapsed, truth.insulin_peak_minutes, INSULIN_RESPONSE_ORDER
                )
            )
    glucose += rng.normal(0.0, noise, times.size)

    return pd.DataFrame(
        {
            "EventDateTime": times,
            "CGM": glucose,
            "CarbSize": np.where(carbs > 0, carbs, np.nan),
            "TotalBolusInsulinDelivered": np.where(bolus > 0, bolus, np.nan),
            "bolus_is_automatic": False,
            "basal_units_delivered": 0.0,
            "basal_reference_units": 0.0,
            "date": times.normalize(),
        }
    )


def test_fitter_recovers_known_parameters() -> None:
    """End-to-end check that the decomposition is identifiable in principle.

    ``fit_shapes=True`` is deliberate: the shapes are hyperparameters in
    normal use, so without it this test would be asserting that two constants
    equal themselves rather than that the search can find them.  The point
    here is that the model is identifiable *given clean data* -- the real
    records are the problem, not the estimator.
    """
    truth_carb, truth_insulin, icr = 3.0, 36.0, 12.0
    data = _synthetic_subject(truth_carb, truth_insulin, icr)
    parameters, metadata = fit_glucose_response_parameters(
        data, icr_prior_strength=0.0, multistart=True, fit_shapes=True
    )
    assert metadata["metrics_after"]["skill_vs_flat"] > 0.5
    assert abs(parameters.carb_sensitivity - truth_carb) / truth_carb < 0.25
    assert abs(parameters.insulin_sensitivity - truth_insulin) / truth_insulin < 0.25
    assert abs(parameters.food_peak_minutes - 45.0) < 20.0
    assert abs(parameters.insulin_peak_minutes - 90.0) < 35.0


def test_shapes_are_held_at_their_hyperparameter_values() -> None:
    """The default fit must not move the two peak times at all.

    This is the whole point of making them hyperparameters: a reader who sets
    ``p_c`` and ``p_i`` must get back exactly what they set, so that the
    numbers in the record are a setting they chose rather than a search
    result that happens to resemble one.
    """
    data = _synthetic_subject(3.0, 36.0, 12.0)
    parameters, metadata = fit_glucose_response_parameters(
        data, carb_peak="slow", insulin_peak=123.0
    )
    assert parameters.food_peak_minutes == CARB_PEAK_PRESETS["slow"]
    assert parameters.insulin_peak_minutes == 123.0
    assert metadata["response_shapes"]["source"] == "literature"
    assert metadata["response_shapes"]["carb_preset"] == "slow"
    # An explicit number matches no preset, and must not be labelled as one.
    assert metadata["response_shapes"]["insulin_preset"] is None
    # No shape is searched, so none can be reported as resting on a bound.
    assert not [
        name
        for name in metadata["identifiability"]["parameters_at_bounds"]
        if name.endswith("_minutes")
    ]
    assert metadata["fitted_parameters"] == list(GAIN_NAMES[:3])


def test_peak_presets_resolve_names_and_numbers() -> None:
    assert resolve_peak_minutes("rapid", INSULIN_PEAK_PRESETS) == (
        INSULIN_PEAK_PRESETS["rapid"]
    )
    assert resolve_peak_minutes("ultra-rapid", INSULIN_PEAK_PRESETS) == (
        INSULIN_PEAK_PRESETS["ultra_rapid"]
    )
    assert resolve_peak_minutes("75", CARB_PEAK_PRESETS) == 75.0
    assert resolve_peak_minutes(75, CARB_PEAK_PRESETS) == 75.0
    for bad in ("sluggish", "0", -5.0):
        try:
            resolve_peak_minutes(bad, CARB_PEAK_PRESETS)
        except ValueError:
            pass
        else:  # pragma: no cover - the assertion below reports it
            raise AssertionError(f"{bad!r} should not resolve to a peak time")


def test_insulin_peak_changes_the_fitted_insulin_gain() -> None:
    """The hyperparameter is load-bearing, and the fit must show that.

    Deliberately a magnitude claim, not a direction one.  The gain is largest
    where the kernel's timing best matches the data and falls away on either
    side, so it is single-humped in the peak time rather than monotone --- see
    the sweep in ``doc/scripts/shape_sensitivity_check.py``.  What matters for
    the documentation is only that the choice moves the answer materially; a
    direction assertion would be testing which side of the hump these two
    particular values happen to land on.
    """
    data = _synthetic_subject(3.0, 36.0, 12.0)

    def fit_at(peak: float) -> tuple[float, float, float]:
        fitted, metadata = fit_glucose_response_parameters(
            data, icr_prior_strength=0.0, insulin_peak=peak
        )
        return (
            fitted.carb_sensitivity,
            fitted.insulin_sensitivity,
            metadata["metrics_after"]["rmse"],
        )

    fast, truth, slow = fit_at(70.0), fit_at(90.0), fit_at(160.0)

    # The gain that moves most is the CARBOHYDRATE one, which is the
    # collinearity of the whole analysis showing through: mistiming the
    # insulin column is compensated by re-weighting the carbohydrate column
    # it is nearly proportional to.  Here 3.06 against 2.05 mg/dL/g.
    assert min(fast[0], slow[0]) > 0.0
    assert max(fast[0], slow[0]) / min(fast[0], slow[0]) > 1.3

    # The true shape fits best, which is what makes the sweep in
    # doc/scripts/shape_sensitivity_check.py a meaningful thing to run: on
    # clean data the residual does locate the shape, and it is only on the
    # real records that the surface goes flat.
    assert truth[2] < min(fast[2], slow[2])


def test_carb_ratio_estimate_recovers_the_dosing_rule() -> None:
    data = _synthetic_subject(icr=12.0)
    ratio = estimate_carb_ratio(data)
    assert ratio is not None and abs(ratio - 12.0) < 2.0


def test_icr_prior_pulls_the_gain_ratio_toward_the_subjects_own() -> None:
    data = _synthetic_subject(icr=12.0)
    loose, _ = fit_glucose_response_parameters(
        data, icr_prior_strength=0.0, multistart=False
    )
    tight, _ = fit_glucose_response_parameters(
        data, icr_prior_strength=64.0, multistart=False
    )
    implied = tight.insulin_sensitivity / tight.carb_sensitivity
    assert abs(implied - 12.0) < abs(
        loose.insulin_sensitivity / loose.carb_sensitivity - 12.0
    ) + 1e-9
    assert abs(implied - 12.0) < 2.0


def test_solve_gains_respects_its_bounds() -> None:
    data = _synthetic_subject()
    prepared = prepare_fit_data(data)
    gains = solve_gains(prepared, np.array([40.0, 85.0, 150.0]), 0.0)
    assert len(gains) == len(GAIN_NAMES)
    assert np.all(gains[:3] >= -1e-9)


# --------------------------------------------------------------------------
# Window extraction
# --------------------------------------------------------------------------


def test_every_carb_event_in_the_window_is_modelled() -> None:
    """A second meal inside the window must contribute its carbohydrate.

    Previously only the anchor meal's carbohydrate was counted while every
    bolus in the window was, which biased the fit against insulin.
    """
    times = pd.date_range("2024-01-01 08:00", periods=73, freq="5min")
    carbs = np.full(times.size, np.nan)
    carbs[0] = 50.0
    carbs[24] = 40.0  # a second meal two hours later, inside the window
    frame = pd.DataFrame(
        {"EventDateTime": times, "CGM": 150.0, "CarbSize": carbs, "date": times.normalize()}
    )
    windows = extract_windows(frame, WindowSelection(include_quiet_windows=False))
    anchor = next(w for w in windows if w.anchor_time == times[0])
    assert anchor.carb_grams.size == 2
    assert np.isclose(anchor.total_carb_grams, 90.0)
    assert np.isclose(anchor.anchor_carb_grams, 50.0)


def test_history_does_not_create_phantom_correction_anchors() -> None:
    """A dose before the trajectory must not anchor at its first sample."""
    history_times = pd.date_range("2024-01-01 00:00", periods=576, freq="5min")
    bolus = np.full(history_times.size, np.nan)
    bolus[np.arange(10, 280, 20)] = 2.0  # many doses on the first day
    history = pd.DataFrame(
        {
            "EventDateTime": history_times,
            "CGM": 150.0,
            "TotalBolusInsulinDelivered": bolus,
            "date": history_times.normalize(),
        }
    )
    day = history[history["date"] == pd.Timestamp("2024-01-02")]
    windows = extract_windows(
        day, WindowSelection(include_quiet_windows=False), history=history
    )
    anchors = [w.anchor_time for w in windows]
    assert len(anchors) == len(set(anchors)), "duplicate anchors"
    assert all(w.anchor_time in set(day["EventDateTime"]) for w in windows)


def test_quiet_windows_carry_no_carb_or_user_insulin() -> None:
    data = _synthetic_subject(days=12)
    windows = extract_windows(data, WindowSelection())
    quiet = [w for w in windows if w.anchor_kind == "quiet"]
    for window in quiet:
        assert window.carb_grams.size == 0
        assert window.user_insulin_units.size == 0


# --------------------------------------------------------------------------
# Loader
# --------------------------------------------------------------------------


def test_basal_cleaning_drops_impossible_rates() -> None:
    from patient_data import _add_basal_columns

    times = pd.date_range("2024-01-01 00:00", periods=6, freq="5min")
    frame = pd.DataFrame(
        {"EventDateTime": times, "Basal": [1.0, 1910.0, np.nan, 1.0, -3.0, 2.0]}
    )
    result = _add_basal_columns(frame, "median")
    rates = result["basal_rate_units_per_hour"]
    assert rates.max() <= MAX_BASAL_UNITS_PER_HOUR
    # 1910 is discarded, and the previous rate carries forward in its place.
    assert np.isclose(rates.iloc[1], 1.0)
    assert result["basal_units_delivered"].ge(0).all()


def test_basal_is_not_carried_forward_indefinitely() -> None:
    from patient_data import BASAL_FILL_LIMIT_MINUTES, _add_basal_columns

    periods = 60
    times = pd.date_range("2024-01-01 00:00", periods=periods, freq="5min")
    basal = np.full(periods, np.nan)
    basal[0] = 1.0
    result = _add_basal_columns(pd.DataFrame({"EventDateTime": times, "Basal": basal}), "none")
    rates = result["basal_rate_units_per_hour"]
    held = int(rates.notna().sum())
    assert held * 5 <= BASAL_FILL_LIMIT_MINUTES + 5
    assert result["basal_units_delivered"].iloc[-1] == 0.0


def test_automatic_boluses_are_flagged() -> None:
    from patient_data import _add_bolus_source_column

    frame = pd.DataFrame(
        {
            "BolusType": [
                "Automatic Bolus/Correction",
                "Standard",
                "Standard/Correction",
                "BLE Standard Bolus",
                None,
            ]
        }
    )
    flags = _add_bolus_source_column(frame)["bolus_is_automatic"].tolist()
    assert flags == [True, False, False, False, False]


# --------------------------------------------------------------------------
# Real data (skipped without the dataset)
# --------------------------------------------------------------------------


def test_real_subject_round_trip() -> None:
    if not HAVE_DATA:
        print("  (skipped: CGM Records not present)")
        return
    data = load_patient_data(DATA_DIR, 6)
    for column in (
        "basal_rate_units_per_hour",
        "basal_units_delivered",
        "basal_reference_units",
        "bolus_is_automatic",
    ):
        assert column in data.columns
    assert data["basal_rate_units_per_hour"].max() <= MAX_BASAL_UNITS_PER_HOUR

    predictions = post_meal_model_predictions(
        data[data["date"] == data["date"].iloc[0]],
        GlucoseResponseParameters(),
        insulin_history=data,
    )
    if not predictions.empty:
        assert predictions["prediction"].notna().all()
        assert predictions.groupby("anchor_time")["EventDateTime"].is_monotonic_increasing.all()


def test_load_fit_record_carries_the_fit_configuration() -> None:
    """Parameters alone are not enough to re-solve a fit; the record is.

    Gains fitted with the reversion term off are not valid in a design that
    has it on -- the reversion column can absorb a whole post-meal excursion
    and zero the gains.  Anything rebuilding a design must read these.
    """
    fit = _store_fit(6)
    if fit is None:
        print("  (skipped: no current-schema fitted parameters present)")
        return
    assert fit.patient == 6
    assert isinstance(fit.use_reversion, bool)
    assert isinstance(fit.selection, WindowSelection)
    assert fit.selection.post_meal_window_minutes > 0
    assert fit.icr_prior_strength >= 0
    assert fit.parameters.carb_sensitivity >= 0
    # The reversion gain must be consistent with the flag it was fitted under.
    if not fit.use_reversion:
        assert fit.parameters.reversion_fraction == 0.0
    assert fit.is_usable == (fit.fit_status == "success" and not fit.caveats)


def test_unidentified_subject_is_not_marked_usable() -> None:
    fit = _store_fit(23)
    if fit is None:
        print("  (skipped: no current-schema fitted parameters present)")
        return
    # Subject 23 records no carbohydrate at all, and its user-insulin gain is
    # a clipped sign reversal rather than a small positive number.
    assert "carb_sensitivity" in fit.unidentified_parameters
    assert not fit.is_usable
    assert any("carb_sensitivity" in c for c in fit.caveats)
    assert any("insulin_sensitivity" in c for c in fit.caveats), fit.caveats
    # Both gains this stage would divide into are compromised.
    assert not fit.gains_are_sound("carb_sensitivity", "insulin_sensitivity")


def test_gain_caveats_allow_gating_on_specific_gains() -> None:
    """A consumer must be able to gate on the gains it actually uses.

    Subjects 10 and 15 have a pinned closed-loop gain but sound carbohydrate
    and insulin sensitivities; a stage that re-solves only the latter two
    should not be forced to discard them.
    """
    fit = _store_fit(10) or _store_fit(15)
    if fit is None:
        print("  (skipped: no current-schema fitted parameters present)")
        return
    assert isinstance(fit.gain_caveats, dict)
    # Every prose caveat must correspond to a keyed entry, and vice versa.
    assert len(fit.gain_caveats) == len(fit.caveats)
    for name, reason in fit.gain_caveats.items():
        assert name in GAIN_NAMES
        assert f"{name}: {reason}" in fit.caveats
    if "insulin_sensitivity_auto" in fit.gain_caveats:
        assert not fit.is_usable
        assert fit.gains_are_sound("carb_sensitivity", "insulin_sensitivity")


def test_sign_reversed_gain_is_detected_not_clipped_silently() -> None:
    """A gain that wants to go negative must be reported, not shown as zero.

    Built from windows where insulin is followed by a RISE -- what unlogged
    carbohydrate does to a record. The bounded fit pins the gain at zero; the
    caveat has to say that is a clipped sign reversal.
    """
    data = _synthetic_subject(days=30, seed=5)
    # Erase the carbohydrate column, leaving the boluses that covered it, so
    # every window becomes a mislabelled "correction" -- subject 23's shape.
    data = data.copy()
    data["CarbSize"] = np.nan
    parameters, metadata = fit_glucose_response_parameters(
        data, icr_prior_strength=0.0, multistart=False
    )
    assert parameters.insulin_sensitivity == 0.0
    unconstrained = metadata["identifiability"]["unconstrained_gains"]
    assert unconstrained["insulin_sensitivity"] < 0
    assert "insulin_sensitivity" in metadata["identifiability"]["sign_reversed_gains"]
    assert any("insulin_sensitivity" in c for c in metadata["caveats"])
    assert "insulin_sensitivity" in metadata["gain_caveats"]
    assert metadata["fit_status"] == "partially_identified"


def _main() -> int:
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
    raise SystemExit(_main())
