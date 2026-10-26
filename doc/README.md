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
python3 doc/scripts/make_overlay_figure.py   # fitted vs rule-of-thumb gains
python3 doc/scripts/carb_granularity_check.py  # the regression-dilution test
python3 doc/scripts/shape_sensitivity_check.py # the hyperparameter sweep
python3 doc/scripts/make_icr_figure.py       # from the derived pump settings
python3 doc/scripts/make_parameter_table.py  # figures/parameter_table.tex
latexmk -pdf -cd doc/analysis_chain.tex
```

`make_icr_figure.py` reads `Derived Pump Settings/`, so it needs
`derive_pump_settings.py` to have run against the current parameter store;
every other script reads the store or the data directly.

The scripts import `patient_data`, `cbg_model_analysis` and
`cbg_parameter_fitting` from the repository root, so the figures track the
code: the residual surfaces go through `prepare_fit_data` and `design_columns`
rather than reimplementing the design matrix, and the parameter table is
generated from the fit rather than transcribed.

## The parameter store

The scripts read `Optimized CBG Model Parameters/` directly — the tracked store
is the single source, and there is deliberately no copy of it under `doc/`.
They require the current `schema_version`, which they import from
`cbg_parameter_fitting` rather than restate, and exit with a clear message on
an older store rather than silently reading absent fields: the gain fields
these figures need did not exist in schema 1, and reading one produced a
confusing `KeyError` before the check was added. Schema 3 moved the two
response peak times out of the fitted set, so a schema-2 store's gains were
fitted against different kernels and are not comparable.

`make_parameter_table.py` additionally refuses a store produced with
`--fit-shapes`, because it states the two peak times once in the caption and
that is only true when they are the same for every subject.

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
