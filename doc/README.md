# Analysis documentation

## Current neural insulin reconstruction

The [CGM and logged-carbs pipeline](cgm_carbs_to_insulin_pipeline.md) uses
both streams as inputs to predict half-hour bolus insulin and basal rate.
The [network design](cgm_carbs_insulin_network.md) explains the layers and
training settings.
The [subject 8 report](cgm_carbs_to_insulin_subject8.md) includes the latest
[run log](results/subject8_cgm_carbs_run_log.json), a
[held-out day plot](figures/subject8_cgm_carbs_heldout_day.png), and
[per-day test errors](figures/subject8_cgm_carbs_test_rmse.png).
Running `python3 train_cgm_carbs_to_insulin.py --patient 8` refreshes the
report, run log, and both figures together.
The [earlier CGM-only experiment](inverse_cgm_pipeline.md) is retained as a
historical comparison.

## Carbohydrate response model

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
