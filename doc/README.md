# Analysis documentation

`analysis_chain.tex` documents the carbohydrate-driven glucose response
pipeline end to end: the AZT1D data and its quirks, the response-kernel model,
window extraction, the variable-projection estimator, the identifiability
problem that dominates the whole analysis, the fitted results, and the
specified-but-unshipped pump-settings stage.

## Rebuilding

Run from the **repository root**, with the AZT1D dataset unpacked so that
`CGM Records/` sits beside the analysis modules:

```sh
python3 doc/scripts/survey_dataset.py       # cohort numbers -> figures/survey.json
python3 doc/scripts/make_figures.py         # figures from the data and the live model
python3 doc/scripts/make_results_figure.py  # figures from the shipped fit
latexmk -pdf -cd doc/analysis_chain.tex
```

The scripts import `patient_data`, `cbg_model_analysis` and
`cbg_parameter_fitting` from the repository root, so the figures track the
code: the residual surfaces go through `prepare_fit_data` and `design_columns`
rather than reimplementing the design matrix.

`make_results_figure.py` reads `Optimized CBG Model Parameters/fit_summary.json`
and requires `schema_version` 2; it refuses an older store rather than silently
reading absent fields. A copy of the summary used for the committed figures is
kept in `figures/fit_summary.json`.

## Provenance of the numbers

Every cohort figure quoted in the text comes from `figures/survey.json`, and
every fitted figure from the parameter store, so the prose and the plots cannot
drift apart. Statements that were not settled when the document was written are
marked in orange "Provisional" boxes.
