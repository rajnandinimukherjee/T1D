# Subject 8: insulin predictions from CGM and logged carbs

This report is refreshed automatically whenever
[`train_cgm_carbs_to_insulin.py`](../train_cgm_carbs_to_insulin.py) is run for
subject 8. The current model takes a complete day's five-minute CGM values,
their observation mask, and logged carbohydrate grams in each half-hour bin.
It predicts total bolus insulin (U per half-hour) and mean basal rate
(U/hour). The [pipeline document](cgm_carbs_to_insulin_pipeline.md) explains
the labels, chronological split, and error measures. The
[network document](cgm_carbs_insulin_network.md) explains the architecture,
why it was chosen, and its hyperparameters.

The script trains a second, otherwise identical network with the carb input
fixed to zero. A training-only clock profile and a linear carb-to-bolus fit
provide simpler comparisons. All figures and metrics below come from the
same latest run.

<!-- BEGIN GENERATED SUBJECT 8 RESULTS -->

Latest run: **2026-12-01T10:56:01+00:00**, seed **7**. The [run log](results/subject8_cgm_carbs_run_log.json) records the split, settings, and full metrics without patient time series.

| Set | Dates | Days |
|---|---|---:|
| Train | 2024-01-12 to 2024-01-29 | 18 |
| Validation | 2024-01-30 to 2024-02-03 | 5 |
| Test | 2024-02-04 to 2024-02-08 | 5 |

The best validation checkpoints were epoch **57** with carbs and epoch **41** without carbs.

### Held-out test metrics

RMSE uses valid half-hour bins. Bolus event F1 requires at least 0.5 U in the same bin, with no timing tolerance.

| Method | Bolus RMSE (U/30 min) | Basal RMSE (U/hour) | Bolus event F1 |
|---|---:|---:|---:|
| CGM + logged carbs network | 0.185 | 0.108 | 0.708 |
| Same network, carbs set to zero | 0.549 | 0.110 | 0.302 |
| Clock profile | 0.551 | 0.197 | 0.464 |
| Linear carbs to bolus¹ | 0.201 | 0.197 | 0.731 |

¹ The linear comparator uses the clock profile for basal rate.

Adding logged carbs changed bolus RMSE from **0.549** to **0.185** U/30 min (66.3% reduction). Basal RMSE changed from **0.110** to **0.108** U/hour. The linear carb fit reached **0.201** U/30 min bolus RMSE.

On the 31 recorded bolus event bins, the carb-input network had precision **1.000**, recall **0.548**, and F1 **0.708**. Its daily bolus total MAE was **1.15 U**, versus **0.61 U** for the linear fit.

| Split | Carb-input bolus RMSE (U/30 min) | Carb-input basal RMSE (U/hour) |
|---|---:|---:|
| Train | 0.168 | 0.083 |
| Validation | 0.212 | 0.114 |
| Test | 0.185 | 0.108 |

### Figures from this run

The first figure shows the middle held-out day (**2024-02-06**): measured CGM, logged carbs, and recorded versus predicted insulin. The second shows RMSE for every held-out day.

![Subject 8 held-out day: CGM, logged carbs, bolus and basal predictions](figures/subject8_cgm_carbs_heldout_day.png)

![Subject 8 bolus and basal RMSE for each held-out day](figures/subject8_cgm_carbs_test_rmse.png)

<!-- END GENERATED SUBJECT 8 RESULTS -->

## Interpretation

The carb input supplies direct information about contemporaneous recorded
meal boluses. A strong bolus result therefore measures how well the network
learns this patient's logged carb-to-bolus relationship; it does not mean CGM
alone identifies meals or insulin. Basal predictions can be compared with
the zero-carb network to measure how much the added carb stream helps them.

This is a retrospective analysis: each estimate may use later glucose and
carb entries from the same day. Results from one patient's held-out days do
not establish performance for other patients or real-time use.

## Reproduce and refresh this report

With the AZT1D source data installed as in [`DATA.md`](../DATA.md), run from
the repository root:

```bash
python3 train_cgm_carbs_to_insulin.py --patient 8
```

That single command updates this report, the tracked
[summary run log](results/subject8_cgm_carbs_run_log.json), and both tracked
figures. It also writes a detailed trace log at
`Generated ML Forecasts/Subject 8/CGM Carbs to Insulin/run_log.json`. The
detailed log contains held-out time series and is ignored by Git. A different
`--seed` or training setting updates the same current-result files.
