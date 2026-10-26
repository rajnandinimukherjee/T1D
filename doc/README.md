# Analysis documentation

`analysis_chain.tex` documents the carbohydrate-driven glucose response
pipeline end to end: the AZT1D data and its quirks, the response-kernel model,
window extraction, the variable-projection estimator, the identifiability
problem that dominates the whole analysis, the fitted results, and the
hour-of-day pump-settings stage.

## Rebuilding

Run from the **repository root**, with the AZT1D dataset unpacked so that
`CGM Records/` sits beside the analysis modules:

```sh
python3 doc/scripts/survey_dataset.py        # cohort numbers -> figures/survey.json
python3 doc/scripts/make_figures.py          # from the data and the live model
python3 doc/scripts/make_results_figure.py   # from the shipped fit
python3 doc/scripts/make_overlay_figure.py   # fitted vs literature parameters
python3 doc/scripts/make_subject_summary_figures.py  # the three worked subjects
python3 doc/scripts/carb_granularity_check.py  # the regression-dilution test
python3 doc/scripts/make_parameter_table.py  # figures/parameter_table.tex
latexmk -pdf -cd doc/analysis_chain.tex
```

The scripts import `patient_data`, `cbg_model_analysis` and
`cbg_parameter_fitting` from the repository root, so the figures track the
code: the residual surfaces go through `prepare_fit_data` and `design_columns`
rather than reimplementing the design matrix, and the parameter table is
generated from the fit rather than transcribed.

## The parameter store

The scripts read `Optimized CBG Model Parameters/` directly — the tracked store
is the single source, and there is deliberately no copy of it under `doc/`.
They require `schema_version` 2 and exit with a clear message on an older
store rather than silently reading absent fields: the gain fields these
figures need did not exist in schema 1, and reading one produced a confusing
`KeyError` before the check was added.

If a script reports a schema mismatch, re-run `fit_cbg_model_parameters.py` to
regenerate the store.

`make_subject_summary_figures.py` also reads `Derived Pump Settings/`, for the
hour-of-day parameters, so `derive_pump_settings.py` has to have been run. It
picks its three worked subjects — best, cohort-median and weakest held-out
skill, among the subjects the pump stage derived — from the stores rather than
from a hard-coded list, so the worked examples follow the fit. It also
recomputes each one's in-sample metrics and compares them against the store's
`metrics_after`, and stops on a disagreement; that check is deliberately not
run against `holdout_test`, which is a refit on the training days and so a
different quantity.

## Provenance of the numbers

Every cohort figure quoted in the text comes from `figures/survey.json`, every
fitted figure from the parameter store, and the per-subject table from
`figures/parameter_table.tex`, so the prose and the plots cannot drift apart.

Two conventions in the table are load-bearing:

- A **dash** means the fit reported the parameter as unidentified. Subject 23
  records no carbohydrate, so its carbohydrate sensitivity is undetermined
  rather than zero.
- An **asterisk** means the gain is resting on an optimiser bound — a
  constraint the fit ran into, not a value the data determined.

Statements that were not settled when the document was written are marked in
orange "Provisional" boxes.
