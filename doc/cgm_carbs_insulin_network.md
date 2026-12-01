# Network used for CGM and carb input to insulin prediction

The current [subject 8 analysis](cgm_carbs_to_insulin_subject8.md) uses
[`CGMCarbInsulinNet`](../train_cgm_carbs_to_insulin.py), a small, noncausal
temporal convolutional network. It receives a complete day of five-minute
CGM values and their observation mask, plus logged carbohydrate grams in
48 half-hour bins. It predicts total bolus insulin and mean basal rate in
those same 48 bins. The [pipeline document](cgm_carbs_to_insulin_pipeline.md)
explains the source-data cleaning and label construction.

## Layer layout

```mermaid
flowchart LR
    A["CGM + observed mask<br/>2 × 288"] --> B["Conv1d: 2 → 32<br/>kernel 5, padding 2 + GELU"]
    B --> C["Average pool by 6<br/>32 × 48"]
    D["Logged carbs / 20 g<br/>1 × 48"] --> E["Concatenate<br/>33 × 48"]
    C --> E
    E --> F["Conv1d: 33 → 32<br/>kernel 1 + GELU"]
    F --> G["5 residual convolution blocks<br/>dilations 1, 2, 4, 8, 16"]
    G --> H["Conv1d: 32 → 2<br/>kernel 1 + softplus"]
    H --> I["Bolus and basal<br/>2 × 48"]
```

Each residual block has one width-three convolution with 32 input and output
channels, symmetric padding equal to its dilation, dropout probability 0.10,
a residual addition, and GELU activation:

$$
H_{\mathrm{next}}=\operatorname{GELU}\left(
H+\operatorname{Dropout}_{0.10}
\bigl(\operatorname{Conv1d}_{k=3,\delta}(H)\bigr)\right).
$$

The width-one output convolution gives two channels. Softplus keeps both
predictions nonnegative. Output channel 1 is multiplied by 2 U to obtain
bolus units per half-hour; channel 2 is multiplied by 0.5 U/hour to obtain
basal rate. The model has **17,026 trainable parameters**: 352 in the CGM
stem, 1,088 in the mixing convolution, 15,520 in the five residual blocks,
and 66 in the head.

The residual stack has a nominal receptive field of
$1+2(1+2+4+8+16)=63$ half-hour positions. It can combine delayed glucose
responses and insulin events across much of the day. Padding limits the
available context near midnight, where positions outside the day contain no
readings. Since the convolutions use symmetric padding, an estimate can use
readings or carb entries **later than its own bin**. This is appropriate for
retrospective reconstruction and is not a real-time prediction setup.

## Why this architecture

- The data have a regular five-minute CGM cadence but the reported insulin
  outcomes are more useful at half-hour resolution. Pooling by six aligns
  the CGM features with the logged carb bins and insulin targets.
- A glucose response to carbs and insulin can take hours. Dilated
  convolutions give the model a broad temporal view without a very deep
  network.
- Subject 8 supplies only 18 training days. The 32-channel design limits
  model size to 17,026 parameters. Dropout and weight decay regularize the
  fit, while residual connections help optimize the dilated stack.
- Both insulin outputs share a glucose-and-carb feature extractor. The
  two-channel head still allows different mappings for sparse bolus events
  and the continuous basal rate.

This was a **pragmatic architecture choice**, not the winner of a search over
network families or sizes. The [latest run log](results/subject8_cgm_carbs_run_log.json)
records its observed performance; it does not establish that this is the
optimal model for the dataset.

## Inputs, loss, and selection

CGM is normalized with the mean and standard deviation of **observed
training readings only**, then clipped to $[-5,5]$. Missing CGM values are
interpolated within their day, and the observation mask tells the network
which values were measured. Logged `CarbSize` is summed into half-hour bins
and divided by 20 g. No bolus or basal value is supplied as input.

For training, recorded bolus targets are divided by 2 U and basal-rate
targets by 0.5 U/hour. The loss averages masked mean squared error over the
two scaled channels. Basal bins with fewer than five known five-minute rates
are masked rather than treated as zero.

| Hyperparameter | Value in default subject 8 run |
|---|---:|
| CGM stem channels | 32 |
| CGM stem kernel and padding | 5, 2 |
| Average-pool width | 6 five-minute samples |
| Residual blocks | 5 |
| Residual kernel | 3 |
| Dilations | 1, 2, 4, 8, 16 |
| Dropout per block | 0.10 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.001 |
| Batch size | 4 days |
| Maximum epochs | 300 |
| Early-stopping patience | 40 epochs |
| Minimum validation-score improvement | $10^{-5}$ |
| Default random seed | 7 |

The checkpoint is selected by the lowest **mean scaled validation RMSE**
across bolus and basal channels. Days are split chronologically. The current
run's exact split, settings, selected epoch, and train/validation/test
metrics are recorded in the [run log](results/subject8_cgm_carbs_run_log.json).
The best weights are held in memory for evaluation; the script writes metrics
and plots, not a model checkpoint.

For the carb-input comparison, the script retrains the **same architecture**
with the carb channel fixed to zero. It resets the random seed before each
fit, so both runs start from the same initialization and batch order. Their
different held-out results measure the contribution of logged carbs for this
particular patient and split.

## Reproduce

With the AZT1D data installed as described in [`DATA.md`](../DATA.md):

```bash
python3 train_cgm_carbs_to_insulin.py --patient 8
```

This command retrains both variants and refreshes the
[subject 8 report](cgm_carbs_to_insulin_subject8.md), run log, and figures.
