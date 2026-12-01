# Historical CGM-only inverse pipeline

This document describes the **first experiment**, in which carbs, boluses,
and basal rates were all outputs. The [current pipeline](cgm_carbs_to_insulin_pipeline.md)
uses **logged carbs as an input** and predicts bolus and basal insulin only.
Its [latest run log](results/subject8_cgm_carbs_run_log.json) and
[plots](cgm_carbs_to_insulin_subject8.md#plots-from-the-latest-run) are linked
from the current results report.

This document describes the pipeline implemented in
[`train_inverse_cgm_inputs.py`](../train_inverse_cgm_inputs.py). The experiment
uses one subject's measured glucose trace for an entire day to estimate three
recorded input streams: carbohydrate intake, bolus insulin, and basal insulin
rate. The [subject 8 report](inverse_cgm_subject8.md) gives the measured
outcome.

The network sees glucose readings **before and after** each estimated event.
Consequently, this is retrospective reconstruction, not a forecast or a method
for real-time insulin dosing.

## 1. Load and align the source records

[`load_patient_data`](../patient_data.py) reads
`CGM Records/Subject 8/Subject 8.csv`, parses `EventDateTime`, converts numeric
columns, orders records, and collapses duplicate timestamps. For duplicates it
takes the median glucose and basal values and the maximum recorded event value.
It removes rows without a timestamp or glucose value. The derived
`basal_rate_units_per_hour` column discards rates outside 0–15 U/hour and
carries the last valid rate forward for at most 60 minutes. Subject 8 has a
recorded basal value on every source row.

Each timestamp is floored to a five-minute slot. Within a slot, the pipeline
averages CGM readings, sums carb and bolus events, and takes the last basal
rate. It then reindexes each calendar day to exactly 288 slots. If a day has
fewer than 90% observed CGM slots or fewer than 90% known basal slots, the
whole day is excluded. For subject 8 this retains 28 complete days.

Let $d$ identify a day, $j\in\{0,\ldots,287\}$ a five-minute slot, and
$b\in\{0,\ldots,47\}$ a half-hour bin. The observed-CGM indicator is

$$
m_{dj}=\mathbf{1}\{\text{a CGM reading is present in slot }(d,j)\}.
$$

Missing glucose is linearly interpolated within the day, with the nearest
observed value used at either edge. The mask is retained, so an interpolated
value is distinguishable from a measurement. No carb or insulin value is used
as a model input.

## 2. Construct supervised targets

The targets represent **amounts over half-hour bins** for carbs and boluses,
and a **mean rate** for basal insulin. For source row $r$, define
$C_r=\max(0,\operatorname{CarbSize}_r)$ grams. A missing `CarbSize` is
treated as zero. `FoodDelivered` is a meal bolus in insulin units, so it is
never substituted for carbohydrate grams.

For bolus units, the row-level quantity is

$$
U_r=\max\!\left(0,
\begin{cases}
\operatorname{TotalBolusInsulinDelivered}_r,&\text{if present},\\
\operatorname{CorrectionDelivered}_r,&\text{otherwise, if present},\\
0,&\text{otherwise}.
\end{cases}\right)
$$

The total bolus already includes its correction component when present; the
two columns are not added together. If $S_{dj}$ is the set of rows assigned
to slot $(d,j)$, the half-hour event targets are

$$
Y^{C}_{db}=\sum_{j=6b}^{6b+5}\sum_{r\in S_{dj}} C_r,
\qquad
Y^{U}_{db}=\sum_{j=6b}^{6b+5}\sum_{r\in S_{dj}} U_r.
$$

Let $R_{dj}$ be the cleaned basal rate for a slot when available, and let
$J_{db}=\{j:6b\leq j\leq6b+5,\ R_{dj}\text{ is known}\}$. The basal label is

$$
Y^{R}_{db}=\frac{1}{|J_{db}|}\sum_{j\in J_{db}}R_{dj}
\quad\text{if }|J_{db}|\geq5;
\qquad Y^{R}_{db}=\mathrm{missing}\text{ otherwise}.
$$

Thus each day produces an input array of shape $2\times288$ and a target
array of shape $3\times48$. Missing basal labels are masked in training and
evaluation; they are not relabelled as zero.

## 3. Split days and scale values

Days remain in chronological order. For $N$ eligible days, validation and
test each receive $\max(3,\operatorname{round}(0.18N))$ days from the end;
the rest form the training set. For subject 8, this gives:

| Set | Dates | Days |
|---|---|---:|
| Training | 2024-01-12 through 2024-01-29 | 18 |
| Validation | 2024-01-30 through 2024-02-03 | 5 |
| Test | 2024-02-04 through 2024-02-08 | 5 |

The glucose mean $\mu_G$ and standard deviation $\sigma_G$ are computed
from **observed training readings only**. The model input is

$$
X_{d,0,j}=\operatorname{clip}\!\left(
\frac{\widetilde G_{dj}-\mu_G}{\max(\sigma_G,1)},-5,5\right),
\qquad X_{d,1,j}=m_{dj},
$$

where $\widetilde G$ is the within-day interpolated glucose series. This
uses no validation or test values to fit normalization. The target channels
are divided by fixed scales $s=(20\,\mathrm{g},\ 2\,\mathrm{U},\ 0.5\,\mathrm{U/hour})$,
so $Z^c_{db}=Y^c_{db}/s_c$. The scales are fixed in code,
not estimated from held-out data.

## 4. Map a glucose day to three input streams

The model is a noncausal temporal convolutional network with 15,971 trainable
parameters. A width-five convolution maps the two input channels to 32 feature
channels. Average pooling over six consecutive five-minute samples reduces
the time axis from 288 to 48 bins. Five residual blocks use width-three
convolutions with dilations $1,2,4,8,16$, respectively. For a block input
$H$, the implemented update is

$$
H'=\operatorname{GELU}\!\left(H+
\operatorname{Dropout}_{0.1}(\operatorname{Conv}_{3,\delta}(H))\right).
$$

The symmetric convolution padding lets each output use glucose from both
sides of its half-hour bin. The nominal receptive field is 63 half-hour bins;
near day boundaries it contains fewer observed bins because of padding. A
width-one convolution maps 32 features to three outputs, and softplus keeps
the predictions nonnegative:

$$
\widehat Z_{d,:,b}=\operatorname{softplus}
\bigl(\operatorname{Conv}_{1}(H_{d,:,b})\bigr),
\qquad \widehat Y^c_{db}=s_c\widehat Z^c_{db}.
$$

The three channels are carbs in g/30 min, bolus in U/30 min, and basal rate
in U/hour. The network is not supplied with a time-of-day feature; the slot
order and day boundaries are implicit in its fixed-length input.

## 5. Fit and select a checkpoint

The script uses AdamW with learning rate $10^{-3}$, weight decay
$10^{-3}$, batch size 4 days, at most 300 epochs, and seed 7 by default.
For channel $c$, let $v^c_{db}$ indicate an available label. The
training loss is the mean of the three channel losses:

$$
\mathcal L=\frac13\sum_{c\in\{C,U,R\}}
\frac{\sum_{d,b}v^c_{db}w^c_{db}
(\widehat Z^c_{db}-Z^c_{db})^2}
{\sum_{d,b}v^c_{db}w^c_{db}}.
$$

By default $w^c_{db}=1$. The optional `--event-weight` argument changes
$w$ for positive carb and bolus labels only; it does not change basal
weights. The reported run uses the default unweighted loss.

After every epoch, the model is scored on validation days with the mean of
the three scaled RMSEs:

$$
S_{\rm val}=\frac13\sum_c
\frac{\sqrt{\operatorname{mean}_{(d,b):v^c_{db}=1}
(\widehat Y^c_{db}-Y^c_{db})^2}}{s_c}.
$$

The lowest-scoring model state is retained. Training stops after 40 epochs
without a validation improvement of at least $10^{-5}$. The test set is
evaluated after this selection. The script does not save a model checkpoint;
rerunning with the same source data and seed repeats the training process.

## 6. Evaluate against a no-CGM baseline

The comparison prediction for channel $c$ and half-hour bin $b$ is the
mean observed training target at that clock bin:

$$
\widehat Y^{c,\mathrm{clock}}_{db}=
\operatorname{mean}_{d'\in\mathrm{train}:v^c_{d'b}=1}Y^c_{d'b}.
$$

It is repeated for every test day and has no CGM input. For each target the
script reports test RMSE and MAE over valid half-hour bins. For carbs and
boluses it also reports RMSE on bins with a positive recorded amount, absolute
error in daily totals, and same-bin event precision, recall, and F1. An event
means at least 5 g of carbs or 0.5 U of bolus in a half-hour bin; both truth
and prediction use the same threshold. There is no timing tolerance across
adjacent bins.

The [subject 8 report](inverse_cgm_subject8.md) records the resulting RMSEs:
6.09 g/30 min for carbs, 0.553 U/30 min for boluses, and 0.112 U/hour for
basal rate. Only basal rate improves over the clock-profile baseline. Sparse
events, delayed glucose response, and automated insulin feedback limit how
well any single glucose trace can identify the recorded inputs.

## Run the analysis

Install the AZT1D records in the layout described in [`DATA.md`](../DATA.md),
then run from the repository root:

```bash
python3 train_inverse_cgm_inputs.py --patient 8 --seed 7 \
  --output /tmp/subject8_inverse_summary.json
```

The command prints the split, selected epoch, model metrics, and baseline
metrics as JSON and writes the same summary to the requested path. No raw
subject records are committed to this repository.
