# T1D: Personalised Insulin Pump Settings from Glucose and Pump data

**Status: exploratory research code, not a finished tool.** Nothing here is
validated against clinical outcomes. Do not enter any output into an insulin
pump or use it to calculate a dose.

**Collaboration.** This project is a collaboration between
[Dr. Rajnandini Mukherjee](https://github.com/rajnandinimukherjee) and
[Sahaja Kanuri](https://github.com/sahaja-kanuri).

**Goal.** Personalised basal rates, insulin-to-carbohydrate ratios (ICR) and correction
factors (CF) for type 1 diabetes on a hybrid closed-loop pump: six 4-hour
blocks, expanded to hourly profiles, estimated from months of personal
time series (glucose, insulin, meals, activity modes).

The repository so far holds the groundwork: an analysis of the public AZT1D
dataset (25 people on automated insulin delivery) that separates how much a
meal raises glucose from how much insulin lowers it, and derives retrospective
hour-of-day settings from that. The work now moves to a digital twin, and then
to reinforcement learning on top of it.

## Where things stand

| Area | Status |
|---|---|
| Glucose response model, per-subject fit, held-out validation (AZT1D) | Done and written up |
| Retrospective hour-of-day settings (basal, CF, ICR) | Done; some subjects refused or partly withheld by design |
| Patient-specific TCN day forecaster | Experimental side track |
| **Digital twin and controller surrogate** | **Immediate next step** |
| Constrained reinforcement learning for settings | **Exploratory research phase**; depends on the twin |

## Read the results first

Start with the **executive summary** at the front of
[doc/analysis_chain.pdf](doc/analysis_chain.pdf): the goal, approach, key
equations, findings, and what cannot be trusted. The full chain from raw
records to pump settings follows it. [doc/README.md](doc/README.md) gives the
order for rebuilding the document and figures.

## Next steps

**Immediate: digital twin**

- [ ] **Twin.** A personalised counterfactual simulator to serve as the RL
      environment: a mechanistic glucose-insulin ODE model fitted per day by
      least squares with a residual term, following the UVA replay method, so
      that past days can be replayed under new settings. Validate on held-out
      weeks.
- [ ] **Controller surrogate.** An open stand-in for the proprietary
      controller, built from published rules, with its unknown parameters
      calibrated on the logged controller decisions, so the simulated
      controller responds to new settings. Validate it separately and run a
      sensitivity analysis.
- [ ] **Replay-search baseline.** Reproduce the search used in the Kovatchev
      et al. (2025) randomised trial (multipliers for 6 segments x 3 settings,
      capped at +/-10%) on the same twin. The trial paper omits its cost
      function and search method, which come from Diaz et al. (2023). Anything
      learned later must beat this baseline.
- [ ] **Planted-error check.** Build twins of simulated patients with
      deliberately wrong settings and test whether the method recovers the
      correct ones.
- [ ] **Open data questions.** Are automatic boluses labelled separately, where
      do sleep/exercise modes come from, and which controller version produced
      the logs.

**Exploratory: constrained reinforcement learning**

- [ ] Frame settings adjustment as a sequential decision problem with bounded
      multiplicative actions (+/-10%, 6 segments x 3 settings) and an
      asymmetric hypo/hyper reward, with a proposed penalty on controller
      workload.
- [ ] Start with an ABBA-style linear actor-critic; compare against TD3 (SAC as
      fallback).
- [ ] Evaluate on held-out days across an ensemble of twins, to guard against
      the agent exploiting one simulator, and head to head against the
      replay-search baseline.
- [ ] Define success criteria before running the comparison.

Reinforcement learning is only worth pursuing if the twin validates against
held-out data.

## Code

| File | Role |
|---|---|
| `patient_data.py` | Loads and cleans one subject's records |
| `cbg_model_analysis.py` | Response kernels, window extraction, forward model |
| `cbg_parameter_fitting.py` | Variable-projection fit and identifiability reporting |
| `fit_cbg_model_parameters.py` | CLI: fit all subjects (`--patient N` for one) |
| `cbg_pump_settings.py`, `derive_pump_settings.py` | Hour-of-day settings from a fit |
| `generate_cbg_model_analysis.py`, `visualization_plots.py` | Model overlay plots |
| `train_cgm_tcn_forecaster.py` | Experimental TCN day forecaster |
| `test_cbg_model.py`, `test_cbg_pump_settings.py` | Tests (some skip without the data) |

```sh
python3 fit_cbg_model_parameters.py
python3 derive_pump_settings.py
python3 test_cbg_model.py
```

Fits are stored under `Optimized CBG Model Parameters/` and derived settings
under `Derived Pump Settings/`. Load a fit with
`cbg_parameter_fitting.load_fit_record()`, not `load_optimized_parameters()`;
the stored schema is versioned and older stores are rejected.

## Data and citation

The dataset is **not** in this repository. Download AZT1D (Khamesian et al.,
2025, CC BY 4.0) from <https://doi.org/10.17632/gk9m674wcx.1> and unpack it so
that `CGM Records/` sits beside `patient_data.py`. [DATA.md](DATA.md) has the
expected layout, BibTeX and the usage disclaimer; [CITATION.cff](CITATION.cff)
is the machine-readable citation. Please cite the AZT1D paper
(arXiv:2506.14789) if you use the data. Personal data used for the digital 
twin will be made open source.
