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
python3 doc/scripts/_sync_params.py          # copy the shipped fit into figures/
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

`_sync_params.py` copies `Optimized CBG Model Parameters/` into
`figures/subjects/` and `figures/fit_summary.json`. Everything downstream reads
those copies and requires `schema_version` 2, refusing an older store rather
than silently reading absent fields. This matters in a git worktree, which may
carry a stale schema-1 store from an older commit — the symptom is a `KeyError`
on a gain field, or two failures in `test_cbg_model.py` complaining about
schema version 1.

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
