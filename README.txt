README - AZT1D 2025 Dataset

Data source and credit
----------------------
The data analysed here is the AZT1D dataset by Saman Khamesian, Asiful Arefeen,
Bithika M. Thompson, Maria Adela Grando and Hassan Ghasemzadeh (Arizona State
University / Mayo Clinic Arizona, 2025), released under CC BY 4.0:

  Paper    https://arxiv.org/abs/2506.14789   (arXiv:2506.14789)
  Data     https://doi.org/10.17632/gk9m674wcx.1   (Mendeley Data, V1)

The dataset itself is NOT in this repository. Download it from the DOI above
and unpack it so that `CGM Records/` sits beside `patient_data.py`. See DATA.md
for the full citation (BibTeX), the expected layout and the usage disclaimer.

This dataset contains real-world data collected from 25 individuals with Type 1 Diabetes (T1D) using Automated Insulin Delivery (AID) systems.

The folder is organized as follows:

1. CGM Records
   - This folder contains 25 subfolders named Subject 1 to Subject 25.
   - Each subject folder contains one CSV file (e.g., Subject 1.csv).
   - The CSV file is the main dataset and includes timestamped records such as:
     - Glucose values (CGM/BGM)
     - Insulin delivery (bolus and basal)
     - Carbohydrate intake
     - Device mode (normal, sleep, exercise)

2. Visual Statistics
   - This folder also contains 25 subfolders (one per subject).
   - Each folder includes multiple images showing daily and summary visualizations.
   - These include:
     - Daily glucose curves with insulin and food markers
     - Number and duration of hyperglycemia and hypoglycemia events
     - Daily statistics like mean, median, max, min values

Notes:
- The CSV files are the core data for analysis.
- The image files are generated for visualization purposes only.
- All times are in local time (Arizona).
- Subject IDs are anonymized.

Python helpers:
- `patient_data.py` provides `load_patient_data(data_dir, patient)`. It parses
  timestamps, cleans CGM, collapses duplicate timestamps, adds a day-level
  `date` column, and derives the insulin columns the model needs:
    * Basal rates above 15 U/h are DISCARDED, not clipped. Subjects 1 and 16
      contain values up to 1917 U/h with a clean break (ordinary rates stop
      near 6). Left in, one such row becomes ~160 units in five minutes.
    * Basal is carried forward as a step function for at most 60 minutes.
      It is recorded on only 58-67% of rows, in bursts with runs of thousands
      of blanks, so beyond that the rate is treated as unknown rather than
      assumed to continue.
    * `basal_units_delivered` uses the ACTUAL gap to the next reading, capped
      at 30 minutes, not a hard-coded five.
    * `basal_reference_units` is a half-hourly time-of-day median profile, so
      the model sees the deviation from usual delivery.
    * `bolus_is_automatic` flags AID boluses (`BolusType` "Automatic...").
- `cbg_model_analysis.py` holds the response model: the kernels, window
  extraction, the single forward prediction, and IOB.
- `cbg_parameter_fitting.py` fits it. `visualization_plots.py` draws it.

The response model
------------------
For a trajectory anchored at t0 with glucose G(t0):

    G(t) = G(t0)
         + carb_sensitivity         * SUM carbs_j * [A_c(t-tc_j) - A_c(t0-tc_j)]
         - insulin_sensitivity      * SUM units_k * [A_i(t-ti_k) - A_i(t0-ti_k)]
         - insulin_sensitivity_auto * (the same, for closed-loop insulin)

A_c and A_i are CUMULATIVE response fractions rising from 0 to 1: the share
of a dose that has acted by time t. A_c is the normalised integral of the gut
absorption rate of Hovorka et al. (2004, Physiol. Meas. 25:905-920),
U_G(t) = D_G*A_G*t*exp(-t/t_max,G)/t_max,G^2, an Erlang-2 density peaking at
t_max,G (reported there as 40 min, with bioavailability A_G = 0.8). Insulin
gets a third compartment for the subcutaneous absorption-then-action lag.

This replaced a model in which BOTH effects were transient bumps returning to
zero. That version asserted, by construction, that glucose returns to its
pre-meal value after four hours regardless of what was eaten or injected --
so it could not represent whether a meal was over- or under-covered, which is
the quantity the whole analysis exists to measure. Against a flat line at the
meal-time glucose it scored -2.5% for subject 1 and -74.5% for subject 16,
i.e. worse than predicting no change at all, while recording "success".

Separating carbohydrate from insulin
------------------------------------
This is the hard part, and it is a data problem, not an optimiser problem.
Meals are bolused in proportion to their size, so corr(carbs, meal bolus)
runs 0.47-0.94 across these subjects and the two effects lie on a nearly
degenerate ridge. Four things work against it:

1. Correction windows. A user bolus with no carbohydrate near it informs
   insulin sensitivity alone. The previous fitter ignored these entirely.
2. A carbohydrate-ratio prior. The rules of 500 and 1800 (ICR = 500/TDD,
   ISF = 1800/TDD) make the implied rise per gram ISF/ICR = 3.6 mg/dL/g
   whatever the total daily dose, so the subject's own carbohydrate ratio --
   read off their meal boluses -- pins the RATIO of the gains even when the
   data cannot. It enters as one extra row of the linear solve, acting on
   exactly the degenerate direction. `--icr-prior-strength 0` disables it.
   NOTE: with the prior on, the fitted gain ratio substantially reflects the
   subject's existing pump setting rather than independent evidence.
3. A separate gain for closed-loop insulin. AID delivers insulin BECAUSE
   glucose is high (corr(CGM, basal) = +0.62 and +0.66 for subjects 6 and 21),
   so a gain fitted to it is confounded by the controller's feedback. Keeping
   it separate holds that out of `insulin_sensitivity`.
4. Modelling EVERY carbohydrate entry inside the window. The old fitter
   counted a later meal's bolus but not its carbohydrate, biasing against
   insulin; 22-88% of windows contain a second meal.

The two response shapes are HYPERPARAMETERS
------------------------------------------
`food_peak_minutes` and `insulin_peak_minutes` are set from the literature and
held fixed. They are NOT fitted. The reason is that neither is a property of a
person:

  * The carbohydrate peak is a property of a MEAL. Glycemic index moves it
    (a high-GI breakfast peaks ~17 min earlier than a macronutrient-matched
    low-GI one, Louie et al. 2012, Nutrients 5:1-9); fat and protein move it
    much further and push the excess out to 3-5 h (Smart et al. 2013,
    Diabetes Care 36:3897; Bell et al. 2015, Diabetes Care 38:1008).
  * The insulin peak is a property of a DELIVERY OCCASION. Formulation sets
    the band -- clamped t(GIR_max) is 94 min for aspart in the abdomen against
    173 min for regular human insulin (Mudaliar et al. 1999, Diabetes Care
    22:1501) -- but the SITE moved it almost as much, 94/111/145 min for the
    same aspart in abdomen/deltoid/thigh. Lispro clamps at 116 +/- 8 min
    (Cengiz et al. 2010, Diabetes Care 33:1009). The ultra-rapid formulations
    are ~10 min earlier, not an hour (Pieber et al. 2019, DOM 21:2068).

AZT1D records neither meal composition nor insulin brand, so there is nothing
to condition either on. All 25 subjects are on AID pumps, which means a rapid
analogue at (usually) an abdominal site -- enough to pick the band.

      preset         minutes   basis
      p_c  fast          25    liquid / high-GI, little fat
           mixed         40    Hovorka t_max,G            <- default
           slow          70    low-GI, or substantial fat/protein
      p_i  ultra_rapid   90    faster aspart, ultra-rapid lispro
           rapid        100    aspart/lispro, abdominal   <- default
           regular      185    regular human insulin

      python3 fit_cbg_model_parameters.py --carb-peak slow --insulin-peak 120

Fitting them instead (`--fit-shapes`) was the previous behaviour and is not
recommended. It did not return physiology: the carbohydrate peak came to rest
exactly on its 15-minute floor for four of 25 subjects and was pushed to 174
of a permitted 180 for another, while the insulin peak ranged 53-263 min.
Those are two extra degrees of freedom absorbing residual along the
carbohydrate/insulin ridge.

The trade is explicit. Holding the shapes fixed costs about 3.6 points of
median held-out skill (11.9% -> 8.3%), and moves the median gains by under 5%
(1.55 -> 1.59 mg/dL/g, 14.7 -> 14.1 mg/dL/U). The two free parameters were
buying prediction without changing the interpretation.

IMPORTANT, and the honest version of the claim: fixing the shapes does NOT
make the gains well determined. Over the plausible literature band alone the
median carb sensitivity varies 1.75x (p_c from 25 to 70 min) and the median
insulin sensitivity 1.64x (p_i from 90 to 145 min). What it buys is that the
dependence is now VISIBLE and CHECKABLE instead of hidden inside a fitted
number that looked like a measurement. Run

      python3 doc/scripts/shape_sensitivity_check.py

to sweep both and see it. The cohort-best point (20, 110 min) beats the
literature point (40, 100) by only 0.6 points of median held-out skill, which
is how flat the surface the old search was climbing actually is.

Fitting
-------
With the shapes given, the model is linear in everything that remains, so the
default fit is ONE bounded linear solve for three gains -- no nonlinear
search, no local minima, nothing to converge. Variable projection is still
there behind `--fit-shapes` (for each candidate shape the gains follow from
the same linear solve, so the search runs in two dimensions instead of seven),
but the shipped fit does not use it. A bolus delay and an insulin peak both
merely shift action later and only their sum is identified, so
`insulin_peak_minutes` carries the whole lag, measured from delivery -- which
is also what makes it comparable to a clamp's t(GIR_max).

      python3 fit_cbg_model_parameters.py
      python3 fit_cbg_model_parameters.py --patient 6

Every record reports identifiability alongside error: which parameters sit at
a bound, the design condition number, the correlation between the carbohydrate
and insulin estimates, gain standard errors, how many correction windows
existed, and -- most importantly -- RMSE against the flat-line baseline and on
HELD-OUT DAYS (every 4th by default). A pooled in-sample RMSE over tens of
thousands of correlated points is not on its own evidence that a model works.
`insulin_sensitivity_auto` is reported beside `insulin_sensitivity`: they are
the same drug estimated from independent evidence, so agreement corroborates
the decomposition.

When a number should not be trusted
-----------------------------------
A gain can be reported as a number and still mean nothing. Each record
carries a `caveats` list -- one plain sentence per such gain -- and the same
information keyed by gain name in `gain_caveats`, so code can gate on the
gains it actually uses rather than parse prose. `fit_status` becomes
"partially_identified" whenever any caveat applies. Three cases arise:

- Nothing in the record can inform the gain. Subject 23 logs no
  carbohydrate at all, so its carb_sensitivity is undetermined, not zero.
- The gain is pinned at a bound, so it is a constraint the fit ran into
  rather than a value the data chose. Subjects 10 and 15, on the
  closed-loop gain.
- The gain is a clipped SIGN REVERSAL. Gains are solved a second time
  without bounds, because a gain at zero may be small or may be held back
  by the constraint, and those mean different things. Subject 23 again:
  386 user boluses, 513 units, no carbohydrate logged, so its windows are
  labelled "correction" when they are really meals with unlogged food, and
  the unconstrained insulin sensitivity is -5.8. Reported as 0.00 that
  reads as "does not respond to insulin". This is a caveat on the
  correction-window strategy generally: such a window is only clean if
  there really was no food, and an unlogged meal is indistinguishable from
  a correction.

  Subject 23 is the easy case, because the assumption fails completely and
  the sign reversal makes it visible. The harder case has no diagnostic at
  all: a subject who logs most meals but skips the occasional snack fails
  the same way by a smaller amount, biasing insulin_sensitivity downward
  without ever producing a sign reversal or hitting a bound. Nothing in
  these records detects that, so read the cohort-level insulin
  sensitivities as a lower bound rather than a point estimate.

Code that re-solves gains or rebuilds a design matrix should load a fit with
`cbg_parameter_fitting.load_fit_record()`, not `load_optimized_parameters()`.
The latter returns the parameters alone, and the parameters alone are not
enough: gains fitted with the reversion term OFF are not valid in a design
that has it on, because the reversion column is strong enough to absorb an
entire post-meal excursion and drive both sensitivities to zero. The window
selection matters for the same reason. `load_fit_record` returns the
parameters together with `use_reversion`, `selection`, `icr_prior_strength`,
`fit_status`, `unidentified_parameters`, `caveats`, `gain_caveats`, the
held-out metrics and the identifiability block. Use `is_usable` for a
conservative all-or-nothing gate, `gains_are_sound("carb_sensitivity",
"insulin_sensitivity")` to gate on particular gains, and
`generalises(threshold)` for held-out skill, which is a separate question:
a fit can be perfectly identified and still describe held-out days barely
better than a flat line.

If you have an old parameter store
----------------------------------
`FIT_SCHEMA_VERSION` is 2. Both loaders REJECT a store written by any other
version outright, with a message telling you to re-run
`fit_cbg_model_parameters.py`. That is deliberate rather than strict: the
model structure changed when version 1 was superseded -- transient response
curves became cumulative, `food_duration_minutes`, `insulin_duration_minutes`
and `iob_duration_minutes` were removed, `bolus_delay_minutes` stopped being
fitted, and `insulin_sensitivity_auto` was added -- so a version-1 number is
not merely stale, it denotes a different quantity. Reading one silently
would be worse than failing. Regenerate with:

      python3 fit_cbg_model_parameters.py

Fitting a subset with `--patient` refreshes only those subjects' files and
deliberately leaves `fit_summary.json` alone, since that file carries one
settings block describing the whole cohort.

Interpretation and limits
-------------------------
- An optional `--use-reversion` term lets glucose drift back toward the
  subject's usual level. It buys roughly 10 points of out-of-sample skill but
  drives `insulin_sensitivity_auto` to zero and roughly halves both
  sensitivities: a regression-to-the-mean device out-predicts the recorded
  insulin and takes over its job. It is OFF by default because these
  parameters exist to be interpreted. Turn it on when prediction is the goal.
- Fitted sensitivities come out roughly 2-3x below what the rules of 500 and
  1800 predict. Two explanations are at least equally plausible and this
  analysis does not distinguish them: in closed-loop data the controller
  damps excursions continuously, so what is measured may be an attenuated
  closed-loop response rather than the open-loop physiological one; or
  self-reported carbohydrate counts carry enough error to attenuate the
  coefficient on them, with the carbohydrate-ratio prior then pulling
  insulin sensitivity down alongside it. Testing carbohydrate-entry
  granularity as a proxy for count error was null (Spearman rho = +0.08,
  p = 0.72), but granularity measures precision while the error that would
  drive attenuation is mostly accuracy, so that neither supports the second
  explanation nor clears it. Separating them would need open-loop records
  from the same subjects, or an independent measure of carb-count error.
  Either way the practical warning holds: do not compare these values
  against open-loop studies, and do not invert them to compute a dose.
- Extended/dual-wave boluses (~100 rows dataset-wide) are treated as
  immediate.

      python3 generate_cbg_model_analysis.py --patient 6 --date 09-12-2023

  `--use-default-parameters` renders the unfitted illustrative model;
  `--parameters-dir` selects another store; `--insulin-peak-minutes` and
  `--carb-peak-minutes` override the two shape hyperparameters for one plot,
  which asks a what-if question rather than contradicting the fit.

      python3 test_cbg_model.py

  Tests the kernel identities, the forward model, window extraction, the
  loader's cleaning, and recovery of known parameters from synthetic data.
  Tests needing the gitignored CSVs skip themselves.

The CBG response overlay is intended for retrospective visual comparison with
CGM records, not insulin dosing or clinical decision-making.

Hour-of-day pump settings
-------------------------
`derive_pump_settings.py` turns a fitted response model into the three
profiles an insulin pump is tuned with -- basal rate, correction factor and
insulin-to-carbohydrate ratio -- at one value per hour of the day. It reads
"Optimized CBG Model Parameters/" and writes "Derived Pump Settings/", one
JSON per subject plus `settings_summary.json`.

      python3 derive_pump_settings.py
      python3 derive_pump_settings.py --patient 6
      python3 derive_pump_settings.py --icr-prior-strength 0

Each gain becomes a low-order Fourier series in the clock hour the dose was
given. Because the model is linear in its gains, that expansion splits one
design column into 2M+1 columns, each the original reweighted by a basis
function, so the model stays linear and the closed-form gain solve carries
over unchanged. The response shapes stay at their hyperparameter values: a
24-point profile on an absorption time constant is not identifiable here. How
much diurnal
structure to keep is chosen by held-out skill, and the flat profile is
always a candidate, so "this subject's data do not support a time-varying
setting" is a reachable answer -- subjects 7 and 24 reach it.

The carbohydrate-ratio prior acts only on the constant term of each series.
Since every harmonic integrates to zero over a day, that pins the daily
average -- which the data cannot pin -- while leaving the hour-of-day shape
to the data. So the LEVEL of the ICR substantially restates the subject's
existing pump setting and is flagged `icr_level_prior_dominated`; the SHAPE
is estimated. Read the shape, treat the level as a sanity check.

Basal is not read off the gains, which work in changes relative to an anchor
and so absorb a steady infusion. It is estimated from what the pump actually
delivered during fasting segments -- no carbohydrate and no user bolus for
four hours -- plus a correction r/ISF for whatever glucose drift the loop
failed to cancel. These subjects are on AID, so this describes what the
controller settled on, not an open-loop basal requirement, and it is not
what a clinical basal test would measure.

Gating is per setting rather than per subject. The correction factor is the
reciprocal of ISF, so it is withheld whenever the fitted ISF leaves
[10,150] mg/dL/U -- 10 of the 21 derived subjects -- while their ICR is still
emitted, because the ICR is a RATIO of the two gains and survives a collapse
that neither gain survives alone. An ISF of 1.7 would imply 53 units to
correct a glucose of 200.

A refusal is a deliberate result, not a gap. A subject that cannot be
derived gets a record of {"status": "refused", "reason": ...} rather than no
file, because which subjects were refused, and why, is itself a finding.
Four subjects are refused, for two different reasons:

  12, 16,  Held-out skill -0.029, -0.094 and -0.039. These have plenty of
  22       data; the subject-level model simply does not beat a flat line on
           held-out days, so an hour-of-day refinement of it cannot be
           meaningful.
  23       `carb_sensitivity` is unidentified -- no carbohydrate events at
           all -- and the fitter flags `insulin_sensitivity` with an
           unconstrained estimate of -6.00 before clipping, insulin
           apparently raising glucose, so the windows feeding it are
           probably mislabelled.

      python3 test_cbg_pump_settings.py

  35 tests, runnable with or without pytest. The two carrying the most
  weight check that zero harmonics reproduce the existing scalar solve
  coefficient for coefficient, and that a known time-varying sensitivity is
  recovered from synthetic data.

NOTHING HERE IS A PUMP SETTING TO USE. These profiles are a retrospective
description of recorded data. They are not validated against any clinical
outcome, were not compared against a reference basal test, and derive from a
model whose two principal gains are weakly identified and partly set by a
prior. They must not be entered into an insulin pump and must not be used to
calculate an insulin dose. Every output file repeats this in its
`disclaimer` field.

Written analysis
----------------
`doc/analysis_chain.tex` documents the whole chain end to end, from the raw
records through the response model to these pump settings, and the built
`doc/analysis_chain.pdf` is tracked so it can be read without a TeX install.
`doc/README.md` gives the rebuild order. The figure scripts under
`doc/scripts/` read the tracked parameter store directly and require
schema_version 3, which they import from `cbg_parameter_fitting` rather than
restate. Schema 3 moved the two response shapes out of the fitted set, so a
schema-2 record's peak times mean something different -- a search result
rather than a setting -- and its gains were fitted against different kernels.

Machine-learning daily forecast:
- `train_cgm_tcn_forecaster.py` trains a patient-specific causal Temporal
  Convolutional Network (TCN) against pre-date CGM history, minimising RMSE,
  then makes a recursive, held-out forecast for one whole day.  It uses 24
  hours of prior glucose by default plus carbohydrate/bolus/basal events,
  sleep/exercise mode, and sine/cosine local-time features.  It does not feed
  observed CGM from the forecast day back to the model.

      python3 train_cgm_tcn_forecaster.py --patient 14 --date 26-02-2024

  Output is written under `Generated ML Forecasts/Subject 14/`: the
  `Readings_*.png` output reuses the standard daily-reading plot from
  `visualization_plots.py` and overlays the forecast on it. The CSV holds the
  timestamped prediction, JSON records RMSE/MAE, and `.pt` is the PyTorch checkpoint. The
  TCN has causal, exponentially dilated convolutions (dilations 1 through 128)
  giving a 511-sample / 42-hour capacity, while the configured 24-hour lookback
  ensures it learns the daily cycle without seeing future glucose values.


Please cite the related publication if you use this dataset for research --
see DATA.md or CITATION.cff for the BibTeX entries.
