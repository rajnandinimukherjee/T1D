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
- `patient_data.py` provides the reusable `load_patient_data(data_dir, patient)`
  loader. It parses timestamps, cleans numeric CGM readings, preserves all CSV
  columns, and adds a day-level `date` column.
- `visualization_plots.py` contains the plotting functions used by
  `generate_visual_statistics.py`.
- `fit_cbg_model_parameters.py` fits one set of meal/insulin response
  parameters per subject using all available days and saves them as JSON in
  `Optimized CBG Model Parameters/`. It minimizes pooled post-meal CGM
  residuals with bounded nonlinear least squares:

      python fit_cbg_model_parameters.py

  Run a single subject with `--patient 6`. The generated
  `fit_summary.json` reports the number of meal trajectories and pooled RMSE.
  Subject 23 has no recorded carbohydrate events, so its saved record is
  explicitly marked as having insufficient meal data rather than inventing a
  fit.
- `generate_cbg_model_analysis.py` loads the saved parameters automatically:

      python generate_cbg_model_analysis.py --patient 6 --date 09-12-2023

  Use `--use-default-parameters` only to render the illustrative, unfitted
  model, or `--parameters-dir` to select a non-default parameter store.

The CBG response overlay is intended for retrospective visual comparison with
CGM records, not insulin dosing or clinical decision-making.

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
