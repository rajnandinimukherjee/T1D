# Inverse CGM experiment: subject 8

This is the **earlier CGM-only experiment**. The
[current model](cgm_carbs_to_insulin_pipeline.md) takes logged carbs as an
input and predicts bolus and basal insulin only; see its
[results and plots](cgm_carbs_to_insulin_subject8.md).

## Question and setup

Can a neural network recover recorded carbohydrate and insulin inputs from a
single day's glucose trace? This experiment uses actual AZT1D subject 8 records.
Subject 8 was chosen because `CarbSize` has recorded meals and the source
`Basal` rate is present on every raw row. The 29 calendar dates include one
partial date; the remaining 28 days meet the 90% CGM and basal coverage rule.
Across those days, 99.2% of five-minute CGM slots are observed and 99.4% of
half-hour basal labels are available.

The input for each day is 288 five-minute CGM values and a binary mask for
observed readings. Missing CGM values are interpolated **within that day**.
The three supervised targets for each of 48 half-hour intervals are:

1. `CarbSize` summed in grams;
2. `TotalBolusInsulinDelivered` summed in units, falling back to
   `CorrectionDelivered` only when the total is missing;
3. mean `Basal` rate in units/hour, masked when fewer than five of six
   five-minute rates are known.

`FoodDelivered` is measured in insulin units and is not treated as carbs.
The model receives no carb, bolus, basal, or device mode inputs. It is a
**retrospective** model: a prediction for an interval can use glucose readings
later in the same day. It cannot be used for real-time inference or dosing.

## Network and training

`train_inverse_cgm_inputs.py` implements a 15,971-parameter noncausal
temporal convolutional network. A five-sample convolution extracts local CGM
features, average pooling reduces 288 samples to 48 intervals, and five
residual convolutions with dilations 1, 2, 4, 8, and 16 cover the day. A
three-channel softplus head predicts nonnegative targets.

Training uses AdamW and the mean squared error of the three target channels
after fixed scaling by 20 g, 2 U, and 0.5 U/hour. The fixed scales put the
three errors on comparable numerical scales. The model is selected at the
lowest validation mean scaled RMSE, with early stopping. The default event
weight is 1 (unweighted loss). A weight of 3 was also checked on validation;
it had a worse validation score for seed 7 (0.2895 versus 0.2815), so the
unweighted configuration is reported.

Days are split chronologically, with no day shared between sets:

| Set | Dates | Days |
|---|---|---:|
| Train | 2024-01-12 to 2024-01-29 | 18 |
| Validation | 2024-01-30 to 2024-02-03 | 5 |
| Test | 2024-02-04 to 2024-02-08 | 5 |

CGM normalization and the comparison baseline are fitted on the training days
only. The baseline predicts each target's mean value for that clock interval
over the training days, without looking at CGM.

## Held-out outcome

All RMSEs below are over half-hour test bins. These results are from the
preselected seed 7 run, whose best checkpoint was epoch 36.

| Target | Network RMSE | Clock-profile RMSE | Units |
|---|---:|---:|---|
| Carbs | 6.09 | 6.02 | g per 30 min |
| Boluses | 0.553 | 0.551 | U per 30 min |
| Basal rate | 0.112 | 0.197 | U/hour |

The network lowers basal RMSE by 43% relative to the clock-profile baseline.
It does not improve carb or bolus RMSE. Many intervals have zero carbs or
bolus, so overall RMSE alone can hide poor event recovery. With a threshold
of at least 5 g for a carb event or 0.5 U for a bolus event in the same
half-hour bin, event F1 was 0.063 for carbs and 0.267 for boluses. The
clock-profile baseline scored 0.258 and 0.464, respectively. The network's
RMSE on bins with any recorded carb intake was 16.67 g. Its mean absolute
error in daily carb totals was 19.19 g.

Three fixed random seeds gave the following test RMSEs with the same data
split and loss. These are stability checks, not a selection over the test set.

| Seed | Best epoch | Carbs (g) | Bolus (U) | Basal (U/hour) |
|---:|---:|---:|---:|---:|
| 3 | 31 | 6.16 | 0.563 | 0.117 |
| 7 | 36 | 6.09 | 0.553 | 0.112 |
| 13 | 114 | 6.34 | 0.580 | 0.126 |

With only 18 training days and sparse, potentially delayed event labels,
the network learned a useful basal response but did not identify individual
meals or boluses reliably. A glucose curve can also reflect unrecorded food,
activity, illness, and the automated insulin controller. Thus these results
do not support accurate reconstruction of all three inputs for this patient.

## Reproduce

From the repository root, with the AZT1D source CSVs installed as described
in `DATA.md`:

```bash
python3 train_inverse_cgm_inputs.py --patient 8 --seed 7
```

The script prints the split, selected epoch, test metrics, and baseline
metrics as JSON. The source data are not included in version control.
