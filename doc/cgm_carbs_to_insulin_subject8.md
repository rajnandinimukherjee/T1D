# Predicting subject 8 insulin from CGM and logged carbs

## Experiment

This is a follow-up to the [CGM-only inverse experiment](inverse_cgm_subject8.md).
It uses the same AZT1D subject, day selection, and chronological split. The
input is now the entire day's five-minute CGM readings, their observation
mask, **and the recorded carb grams in each half-hour bin**. The network
predicts two half-hour output streams:

- total bolus insulin delivered, in U per 30 minutes;
- mean basal insulin rate, in U/hour.

The supervised labels are the actual `TotalBolusInsulinDelivered` values
(falling back to `CorrectionDelivered` if total is absent) and cleaned `Basal`
rates. Carbs come from `CarbSize`; `FoodDelivered` is measured in insulin
units and is not used as a carb input. The [current pipeline](cgm_carbs_to_insulin_pipeline.md)
details timestamp cleaning, five-minute alignment, half-hour binning, the
network, and the loss.

The CGM branch uses a width-five convolution and pools 288 readings into 48
half-hour features. The 48 logged carb totals, divided by 20 g, are appended
as a feature channel. A width-one mixing convolution and five dilated residual
blocks (dilations 1, 2, 4, 8, 16) produce two nonnegative insulin outputs.
The model has 17,026 trainable parameters. Its loss is mean squared error
averaged across bolus/2 U and basal/0.5 U/hour, masking unknown basal labels.
AdamW, batch size 4 days, and validation early stopping match the prior run.

To isolate the contribution of carbs, the script also trains the **same
network with its carb channel set to zero**. Each run starts from the same
random initialization and batch order for its seed. A no-CGM clock-profile
baseline and a training-only linear carb-to-bolus fit provide simpler
comparisons. The linear comparator is
`max(0, intercept + slope × carbs_in_bin)` for bolus and uses the clock
profile for basal.

| Set | Dates | Days |
|---|---|---:|
| Train | 2024-01-12 through 2024-01-29 | 18 |
| Validation | 2024-01-30 through 2024-02-03 | 5 |
| Test | 2024-02-04 through 2024-02-08 | 5 |

## Held-out performance

The table uses the preselected seed 7. RMSEs are over all valid test
half-hour bins. The with-carbs network's best validation checkpoint was at
epoch 57; the without-carbs checkpoint was at epoch 41.

| Method | Bolus RMSE (U/30 min) | Basal RMSE (U/hour) | Bolus event F1 |
|---|---:|---:|---:|
| CGM + logged carbs network | **0.185** | **0.108** | 0.708 |
| Same network, carb channel zero | 0.549 | 0.110 | 0.302 |
| Clock-profile baseline | 0.551 | 0.197 | 0.464 |
| Linear carbs-to-bolus baseline | 0.201 | 0.197* | **0.731** |

\* The linear comparator uses the clock-profile basal prediction; it does
not fit basal from carbs.

Adding carbs reduced bolus RMSE by **66%** relative to the identical
network without carbs. The network also improved bolus RMSE by about 8%
relative to the simple linear carb fit. The gain in basal RMSE was small
in the seed 7 pair (0.110 to 0.108 U/hour); CGM alone already predicted
basal much better than the clock profile.

Event F1 uses a 0.5 U threshold for both recorded and predicted boluses in
the **same** half-hour bin, without a timing tolerance. Of 31 test event
bins, the with-carbs network predicted 17 at or above the threshold; all 17
were event bins (precision 1.00, recall 0.548). Its bolus RMSE on bins with
any bolus was 0.364 U. Its mean absolute error in daily bolus totals was
1.15 U, whereas the linear comparator achieved 0.61 U, so the network's
slightly better bin RMSE did not translate to better daily totals.

The with-carbs network's bolus/basal RMSE was 0.168/0.083 on train days,
0.212/0.114 on validation days, and 0.185/0.108 on test days. The held-out
errors are higher than training errors but the bolus benefit persists.

## Seed check

The same split and settings were run with three fixed seeds. Each row shows
test RMSE.

| Seed | With carbs bolus | Without carbs bolus | With carbs basal | Without carbs basal |
|---:|---:|---:|---:|---:|
| 3 | 0.210 | 0.546 | 0.112 | 0.126 |
| 7 | 0.185 | 0.549 | 0.108 | 0.110 |
| 13 | 0.188 | 0.589 | 0.108 | 0.120 |

Across seeds, mean test bolus RMSE was 0.194 U with carbs and 0.561 U
without; mean basal RMSE was 0.109 and 0.119 U/hour, respectively.

## Plots from the latest run

The [seed 7 run log](results/subject8_cgm_carbs_run_log.json), created on
2026-12-01, records the split, hyperparameters, best epochs, and metrics.
It excludes individual patient readings. A detailed local run log with
held-out traces is written to
`Generated ML Forecasts/Subject 8/CGM Carbs to Insulin/run_log.json` and is
ignored by Git. The plotting script reads that detailed log. The displayed
day, 2024-02-06, is the middle of the five test days rather than a day
selected for good performance.

![Held-out subject 8 day with CGM, logged carbs, and insulin predictions](figures/subject8_cgm_carbs_2024-02-06.png)

![Bolus and basal RMSE for each of the five held-out days](figures/subject8_cgm_carbs_test_rmse.png)

## Interpretation and reproduction

For this patient, logged carb and bolus entries are strongly linked: the
training-bin correlation is 0.949, and every one of the 112 training bins
with recorded carbs also has a recorded bolus. The carb channel therefore
supplies direct information about *contemporaneous recorded boluses*. This
result is evidence that the network learns the patient's logged carb-to-bolus
pattern; it is not evidence that CGM alone reveals meal boluses. The linear
comparator's near-matching performance reinforces that point.

The model is retrospective and may use glucose or carb entries later than the
insulin bin it predicts. The test set contains only five days from one
patient, so the result does not establish performance on other people or in
real-time use.

From the repository root, with the source data installed as in [`DATA.md`](../DATA.md):

```bash
python3 train_cgm_carbs_to_insulin.py --patient 8 --seed 7 \
  --output doc/results/subject8_cgm_carbs_run_log.json \
  --run-log 'Generated ML Forecasts/Subject 8/CGM Carbs to Insulin/run_log.json'
python3 doc/scripts/plot_cgm_carbs_insulin_run.py \
  --run-log 'Generated ML Forecasts/Subject 8/CGM Carbs to Insulin/run_log.json' \
  --output-dir doc/figures
```

The training script prints train, validation, and test metrics as JSON, along
with the clock-profile and linear baselines. The detailed log stays outside
version control; the summary log and figures are tracked.
