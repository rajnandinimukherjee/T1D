# CGM and logged carbs to insulin: analysis pipeline

This is the **current** neural inverse analysis, implemented by
[`train_cgm_carbs_to_insulin.py`](../train_cgm_carbs_to_insulin.py). It takes a
complete day's CGM trace **and logged carbohydrate entries** as inputs and
estimates the recorded bolus insulin and basal rate throughout that day. The
[subject 8 results](cgm_carbs_to_insulin_subject8.md), [run log](results/subject8_cgm_carbs_run_log.json),
and [plots](#plots-and-run-log) are refreshed together by each subject 8 run.
The [network design document](cgm_carbs_insulin_network.md) gives the layer
layout, parameter count, rationale, and hyperparameters.

The earlier [CGM-only experiment](inverse_cgm_subject8.md) tried to predict
carbs as a third output. That remains a separate historical comparison. In
the current model, **carbs are never an output**.

## 1. Build daily examples

The script calls [`load_patient_data`](../patient_data.py), which parses the
AZT1D subject CSV, collapses duplicate timestamps, cleans CGM and basal
values, and retains recorded events. `make_days` in the earlier
[`train_inverse_cgm_inputs.py`](../train_inverse_cgm_inputs.py) floors each
timestamp to a five-minute slot and makes one 288-slot grid per calendar day.
Days with less than 90% CGM or basal coverage are excluded. Missing CGM is
interpolated within the day and accompanied by an observation mask. Basal
rates outside 0–15 U/hour are discarded; a valid rate is carried forward
for at most 60 minutes.

For day $d$, five-minute slot $j=0,\ldots,287$, and half-hour bin
$b=0,\ldots,47$, define:

$$
X^{G}_{dj}=\operatorname{clip}\left(
  \frac{\widetilde G_{dj}-\mu_{G,\mathrm{train}}}
       {\max(\sigma_{G,\mathrm{train}},1)},-5,5\right),
\qquad X^{M}_{dj}=\mathbf{1}\{G_{dj}\text{ was observed}\}.
$$

$\widetilde G$ is interpolated CGM. The mean and standard deviation use
**observed training readings only**. The carb input is the logged `CarbSize`
grams summed within each half-hour bin, scaled by 20 g:

$$
X^{C}_{db}=\frac{1}{20\,\mathrm{g}}
\sum_{j=6b}^{6b+5}\sum_{r\in S_{dj}}
\max(0,\operatorname{CarbSize}_{r}).
$$

Here $S_{dj}$ is the set of source records assigned to slot $(d,j)$; missing
`CarbSize` is treated as zero. `FoodDelivered` is measured in insulin units
and is not a carbohydrate input. Thus each example has a $2\times288$ CGM
array (values and mask) and a $48$-element logged-carb array.

## 2. Construct insulin targets

Each output bin contains total bolus insulin in **U per 30 minutes** and mean
basal **rate in U/hour**. For each source row, the bolus is
`TotalBolusInsulinDelivered` when present, otherwise
`CorrectionDelivered` when present, otherwise zero. The two insulin columns
are not added because total bolus already includes its correction part.
Negative values are clipped to zero. Let $U_r$ denote that row-level bolus:

$$
Y^U_{db}=\sum_{j=6b}^{6b+5}\sum_{r\in S_{dj}} U_r.
$$

Let $R_{dj}$ be the cleaned basal rate assigned to slot $(d,j)$, and let
$J_{db}=\{j:6b\leq j\leq6b+5,\ R_{dj}\text{ is known}\}$. The basal target
is the mean of available rates. A bin is labelled missing when fewer than
five rates are known:

$$
Y^R_{db}=\frac{1}{|J_{db}|}\sum_{j\in J_{db}}R_{dj},
\qquad |J_{db}|\geq5.
$$

The network predicts $\widehat Y^U$ and $\widehat Y^R$; it never receives
either insulin target as input. Missing basal targets are masked in the loss
and metrics.

## 3. Network, loss, and day split

A width-five convolution extracts 32 channels of five-minute CGM features,
then average pooling by six makes 48 half-hour features. The scaled carb
input $X^C$ is concatenated as a 33rd feature channel. A width-one mixing
convolution returns to 32 channels, followed by five residual convolutions
with dilations $1,2,4,8,16$. A two-channel softplus head gives nonnegative
bolus and basal predictions. The network has 17,026 parameters. Convolution
padding is symmetric, so a bin's estimate can use later glucose and carb
entries in the day. This is **retrospective**, not a real-time predictor.

The loss is the mean of two masked mean squared errors after scaling bolus
by 2 U and basal by 0.5 U/hour. With $s_U=2$ U, $s_R=0.5$ U/hour, and
$v^c_{db}=1$ when label $Y^c_{db}$ is known,

$$
\mathcal L=\frac12\sum_{c\in\{U,R\}}
\frac{\sum_{d,b}v^c_{db}\left(
  \frac{\widehat Y^c_{db}-Y^c_{db}}{s_c}\right)^2}
{\sum_{d,b}v^c_{db}}.
$$

Days are split chronologically. For $N$ eligible days, validation and test
each receive $\max(3,\operatorname{round}(0.18N))$ days; the rest train.
The [current report](cgm_carbs_to_insulin_subject8.md) lists the exact dates
from the latest run. By default, AdamW uses learning rate $10^{-3}$, weight
decay $10^{-3}$, batch size 4 days, and a maximum of 300 epochs. The
checkpoint with the lowest mean scaled validation RMSE is retained, with
patience 40 by default. The actual settings and selected epoch are recorded
in the [run log](results/subject8_cgm_carbs_run_log.json).

## 4. Controlled comparisons and metrics

The script resets the random seed and trains the **same architecture** with
the carb channel fixed to zero. This isolates the effect of logged carbs.
It also evaluates a training-only mean clock profile and a linear fit from
half-hour carb grams to bolus units. The held-out test metrics include RMSE,
MAE, bolus-event F1 at 0.5 U per bin, and daily bolus total MAE. The F1
comparison requires the event in the same half-hour bin; there is no timing
tolerance.

The [run log](results/subject8_cgm_carbs_run_log.json) records the exact
seed, split, hyperparameters, best epochs, and train/validation/test metrics.
It has no row-level patient data. The detailed log used for plotting is kept
locally at
`Generated ML Forecasts/Subject 8/CGM Carbs to Insulin/run_log.json`,
which is ignored by Git because it contains held-out time series.

## Plots and run log

The [held-out day plot](figures/subject8_cgm_carbs_heldout_day.png) shows the
middle test day, selected by position rather than by its error. It displays
CGM, logged carbs, recorded bolus and basal, and predictions with and without
carbs. The [five-day error plot](figures/subject8_cgm_carbs_test_rmse.png)
compares bolus and basal RMSE on each test day. Both were generated from the
detailed log by
[`plot_cgm_carbs_insulin_run.py`](scripts/plot_cgm_carbs_insulin_run.py).

To refresh the summary, detailed log, figures, and subject 8 report from
locally installed AZT1D records, run from the repository root:

```bash
python3 train_cgm_carbs_to_insulin.py --patient 8
```
