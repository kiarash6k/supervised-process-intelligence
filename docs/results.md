# Results

Measured results of the pipeline on both data sets.

## Evaluation results

The following values come from `results_helpdesk.csv` and `results_rabobank.csv`
with seed 42. Each prefix has equal weight. Both metrics are in hours and
lower values are better. "Activity" is the mean per last activity baseline. On another platform,
for example in Docker, the Random Forest values can differ by about 0.1 h.
Ridge values on Rabobank can differ by about 0.03 h across platforms.

| Dataset | Split | Prefixes | Mean MAE | Mean RMSE | Activity MAE | Activity RMSE | Ridge MAE | Ridge RMSE | Forest MAE | Forest RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Helpdesk | validation | 2,127 | 208.52 | 263.74 | 200.06 | 247.61 | 164.04 | 192.71 | 156.52 | 187.30 |
| Helpdesk | test | 2,695 | 303.09 | 358.43 | 277.90 | 319.74 | 172.76 | 198.85 | 147.42 | 177.99 |
| Rabobank | validation | 45,295 | 159.08 | 167.98 | 149.71 | 175.07 | 132.72 | 163.23 | 117.61 | 164.16 |
| Rabobank | test | 51,432 | 158.46 | 168.04 | 149.37 | 175.64 | 134.04 | 165.17 | 118.29 | 163.85 |

### Comparison with both baselines

Random Forest had the lowest overall test MAE and RMSE on both logs.
The following comparisons use the same test prefixes for every model
within each log. Mean predicts the global training mean. Activity predicts
the training mean for the last observed activity.

**Table 1. Test error reductions relative to each baseline.** Each entry is
the baseline error minus the model error in hours, followed by the reduction
as a percentage of the baseline error. Positive values indicate improvement.
Differences use unrounded scores from the overall results above.

| Dataset | Model | Baseline | MAE reduction | RMSE reduction |
|---|---|---|---:|---:|
| Helpdesk | Activity | Mean | +25.18 (+8.3%) | +38.69 (+10.8%) |
| Helpdesk | Ridge | Mean | +130.33 (+43.0%) | +159.58 (+44.5%) |
| Helpdesk | Random Forest | Mean | +155.66 (+51.4%) | +180.44 (+50.3%) |
| Helpdesk | Ridge | Activity | +105.14 (+37.8%) | +120.90 (+37.8%) |
| Helpdesk | Random Forest | Activity | +130.48 (+47.0%) | +141.75 (+44.3%) |
| Rabobank | Activity | Mean | +9.09 (+5.7%) | -7.61 (-4.5%) |
| Rabobank | Ridge | Mean | +24.42 (+15.4%) | +2.87 (+1.7%) |
| Rabobank | Random Forest | Mean | +40.17 (+25.4%) | +4.19 (+2.5%) |
| Rabobank | Ridge | Activity | +15.33 (+10.3%) | +10.47 (+6.0%) |
| Rabobank | Random Forest | Activity | +31.08 (+20.8%) | +11.79 (+6.7%) |

On Helpdesk, Random Forest reduced both errors by about half relative to
Mean. On Rabobank, it reduced MAE by 40.17 h but RMSE by only 4.19 h.
Activity also improved MAE on Rabobank, yet its RMSE increased by 7.61 h
(Table 1). The improvement in average absolute error did not extend to
the squared errors, which give greater weight to large misses.

A constant median, which is not one of these two baselines, has a lower MAE
and RMSE than all four models on Rabobank, see
[Comparison with median baselines](#comparison-with-median-baselines).

### Prediction accuracy by prefix length

**Table 2. Test MAE and RMSE in hours by exact number of observed events.**
Each eligible case contributes one prefix at each length it reaches before
completion. Counts apply to every model. Source: `errors_by_length_<name>.csv`.

| Dataset | Length | Prefixes | Mean MAE | Mean RMSE | Activity MAE | Activity RMSE | Ridge MAE | Ridge RMSE | Forest MAE | Forest RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Helpdesk | 2 | 687 | 273.57 | 327.61 | 267.09 | 319.12 | 177.40 | 204.10 | 165.53 | 194.22 |
| Helpdesk | 5 | 136 | 440.05 | 463.16 | 380.54 | 401.69 | 155.79 | 181.29 | 113.55 | 143.92 |
| Helpdesk | 10 | 1 | 333.22 | 333.22 | 328.75 | 328.75 | 71.79 | 71.79 | 205.10 | 205.10 |
| Rabobank | 2 | 6,991 | 166.52 | 174.31 | 167.83 | 188.04 | 134.61 | 155.53 | 94.79 | 133.59 |
| Rabobank | 5 | 4,026 | 160.90 | 170.15 | 148.37 | 181.53 | 122.61 | 156.23 | 106.62 | 149.52 |
| Rabobank | 10 | 1,525 | 151.52 | 163.07 | 152.78 | 183.98 | 140.98 | 176.31 | 145.83 | 199.44 |

On [Helpdesk](../artifacts/errors_by_length_helpdesk.png), both errors
decreased for Ridge and Random Forest from length 2 to 5, while both
baselines became less accurate. Only one case reached length 10 before
completion. Its MAE and RMSE equal the absolute error of that single
prediction for each model, so it cannot establish a trend (Table 2).

On [Rabobank](../artifacts/errors_by_length_rabobank.png), Random Forest
had the lowest MAE and RMSE at lengths 2 and 5. At length 10, Ridge had
the lowest MAE and Mean had the lowest RMSE. Random Forest still beat
Mean on MAE (145.83 vs 151.52 h), but its RMSE was considerably higher
(199.44 vs 163.07 h). The overall ranking therefore hides a reversal at
later prefixes (Table 2).

**Table 3. Random Forest errors for the same cases across lengths.**
To check whether changes in case composition explain these patterns,
we filtered `predictions_<name>.csv` to Random Forest test predictions.
We retained the case IDs present at length 5 for Helpdesk and length 10
for Rabobank, then recomputed both metrics at each listed length.

| Dataset | Cases | Length | MAE (h) | RMSE (h) |
|---|---:|---:|---:|---:|
| Helpdesk | 136 | 2 | 161.81 | 194.70 |
| Helpdesk | 136 | 5 | 113.55 | 143.92 |
| Rabobank | 1,525 | 2 | 103.13 | 169.74 |
| Rabobank | 1,525 | 5 | 119.09 | 163.02 |
| Rabobank | 1,525 | 10 | 145.83 | 199.44 |

For the same 136 Helpdesk cases, both errors fell from length 2 to 5.
For the same 1,525 Rabobank cases, MAE rose at each step. RMSE initially
fell and then rose sharply at length 10 (Table 3). The rise in Rabobank
MAE therefore persists even when the cases are held fixed. These results
describe cases that reached the selected lengths, not all cases in the log.

### Overestimation and underestimation

Signed error is predicted minus actual remaining time. A positive group
mean indicates overestimation on average and a negative mean indicates
underestimation. A mean near zero can hide large errors of opposite signs.

**Table 4. Mean signed error in hours on the test set.** All includes every
prefix length, with equal weight per prefix. The other rows use exact
lengths. Sources: `predictions_<name>.csv` and `signed_error_by_length_<name>.csv`.

| Dataset | Length | Prefixes | Mean | Activity | Ridge | Random Forest |
|---|---|---:|---:|---:|---:|---:|
| Helpdesk | All | 2,695 | +187.25 | +184.47 | +56.31 | +39.38 |
| Helpdesk | 2 | 687 | +157.34 | +153.33 | +51.39 | +36.49 |
| Helpdesk | 5 | 136 | +430.97 | +363.78 | +76.10 | +68.99 |
| Helpdesk | 10 | 1 | +333.22 | +328.75 | +71.79 | +205.10 |
| Rabobank | All | 51,432 | +140.27 | +131.42 | +110.06 | +91.58 |
| Rabobank | 2 | 6,991 | +152.38 | +155.58 | +116.99 | +67.41 |
| Rabobank | 5 | 4,026 | +143.90 | +132.32 | +100.41 | +79.37 |
| Rabobank | 10 | 1,525 | +128.12 | +132.50 | +111.96 | +118.75 |

All four models overestimated remaining time on average on both logs.
Random Forest had the smallest overall mean bias, but still overestimated
by 91.58 h on Rabobank. Its mean signed error grew from +67.41 h at
length 2 to +118.75 h at length 10 (Table 4). On Helpdesk, its MAE fell
between lengths 2 and 5 even as its positive bias grew (Tables 2 and 4).

Test prefixes had less time left on average than training prefixes:
682 h versus 869 h on Helpdesk and 55 h versus 195 h on Rabobank.
For the global mean baseline, this difference directly explains the
average overestimation. On Rabobank, the test period starts on 26 February
2014 and the log ends on 2 April 2014. This limits the remaining time
of any test prefix to about 844 h, whereas training prefixes have up to
9,096 h left. The shift towards shorter remaining times likely also
contributed to the other models' overestimation.

The Rabobank validation window was shorter still (630.59 h). The maximum
observed remaining time was 627.05 h on validation and 814.91 h on test,
compared with 9,096.41 h on training. All three values refer to time left at a prefix.

To check the averages in `artifacts/predictions_<name>.csv`, filter to
`model = mean_baseline`. The constant prediction is the training mean.
Group `actual_hours` by `set` for the validation and test means and maxima.
The training maximum comes from `remaining_time` in
`features_rabobank_train.csv`. The split boundaries are in `split_rabobank.json`.

**Table 5. Random Forest test errors by last activity.** The table shows
the four most common activities on each log and the most frequent Helpdesk
activity with a negative mean error. The last column is the percentage of
prefixes for which the prediction exceeded the actual time. Sources:
`signed_error_by_activity_<name>.csv` and `predictions_<name>.csv`.

| Dataset | Last activity | Prefixes | Mean signed error (h) | Overestimated |
|---|---|---:|---:|---:|
| Helpdesk | Resolve ticket | 731 | +86.65 | 97.9% |
| Helpdesk | Assign seriousness | 707 | +2.12 | 58.3% |
| Helpdesk | Take in charge ticket | 683 | +33.55 | 64.9% |
| Helpdesk | Wait | 440 | +51.74 | 68.6% |
| Helpdesk | Require upgrade | 91 | -25.84 | 51.6% |
| Rabobank | Assignment | 10,532 | +102.86 | 86.7% |
| Rabobank | Open | 6,992 | +62.92 | 85.3% |
| Rabobank | Status Change | 6,720 | +87.33 | 86.3% |
| Rabobank | Operator Update | 6,273 | +104.57 | 84.5% |

After Resolve ticket, Random Forest overestimated the remaining time
for 97.9% of Helpdesk prefixes. After Require upgrade, the mean error
was negative even though just over half of the predictions were too high.
The underestimates outweighed the overestimates in magnitude. On Rabobank,
the model overestimated more than 84% of prefixes in each of the four
most frequent activity groups (Table 5).

The [Helpdesk scatter plot](../artifacts/actual_vs_predicted_helpdesk.png)
and [Rabobank scatter plot](../artifacts/actual_vs_predicted_rabobank.png)
show actual remaining time on the horizontal axis and predicted remaining
time on the vertical axis, both in hours. Points above the diagonal are
overestimates and points below it are underestimates. Overlapping points
can obscure frequencies, so Table 5 reports the shares directly.

The `prefixes` column in `errors_by_length_<name>.csv` counts only test
prefixes of exactly 2, 5 and 10 events under the default configuration.
The counts are repeated for each model. Training and validation prefixes
are excluded.

| Dataset | Length 2 | Length 5 | Length 10 |
|---|---:|---:|---:|
| Helpdesk | 687 | 136 | 1 |
| Rabobank | 6,991 | 4,026 | 1,525 |

For Helpdesk, the error at length 10 therefore describes a single test case.

### Comparison with median baselines

Both baselines of the pipeline predict a training mean, which is the best constant for the squared
error. For the absolute error the best constant is the median. As an additional check, made after the
test results were known and not used to select any model, `python -m checks.median_baselines` fits
median baselines on the training prefixes only and measures them on the same test prefixes.

**Table 6. Test errors of constant and median predictions and of Random Forest in hours.** All prefix
lengths. Sources: `median_baselines.csv` and `results_<name>.csv`.

| Dataset | Prediction | MAE | RMSE |
|---|---|---:|---:|
| Helpdesk | Training median | 290.96 | 344.53 |
| Helpdesk | Training median per last activity | 266.87 | 307.08 |
| Helpdesk | Always zero | 681.56 | 746.95 |
| Helpdesk | Random Forest | 147.42 | 177.99 |
| Rabobank | Training median | 54.78 | 97.22 |
| Rabobank | Training median per last activity | 55.17 | 92.21 |
| Rabobank | Always zero | 54.88 | 107.57 |
| Rabobank | Random Forest | 118.29 | 163.85 |

On Helpdesk, the forest has about half the error of the better median baseline. On Rabobank the result
is reversed: each median baseline has less than half the MAE of the forest, and so does a constant zero.
The remaining times in the Rabobank test set are short (median 8.7 h), while the training set has a long
tail (mean 195.15 h, median 24.98 h). All four models of the pipeline aim at the mean of the training
targets and overestimate the later cases on average. The improvement of the forest over the mean
baselines on Rabobank therefore does not make it a good predictor for the absolute error. A model
trained on the absolute error was not tried.

### Test errors over samples of cases

The test set is one sample of cases. `python -m checks.bootstrap_rmse` draws the test cases with
replacement 1,000 times, with the seed of `config/pipeline.yaml`, and keeps all prefixes of a case
together. All models are measured on the same samples.

**Table 7. Mean test error in hours over 1,000 samples of cases, with the 95% interval.** Source:
`bootstrap_<name>.csv`.

| Dataset | Length | Metric | Mean | Activity | Ridge | Random Forest |
|---|---|---|---:|---:|---:|---:|
| Helpdesk | All | MAE | 303.1 [296.8, 309.6] | 277.9 [272.0, 284.5] | 172.7 [165.9, 179.9] | 147.4 [141.6, 153.0] |
| Helpdesk | All | RMSE | 358.4 [352.8, 364.1] | 319.8 [314.1, 326.0] | 198.8 [192.0, 205.7] | 177.8 [170.4, 184.7] |
| Helpdesk | 2 | MAE | 273.7 [260.6, 286.9] | 267.2 [254.7, 280.2] | 177.3 [170.0, 184.8] | 165.5 [157.8, 173.2] |
| Helpdesk | 2 | RMSE | 327.7 [315.8, 339.8] | 319.2 [307.3, 331.4] | 204.0 [196.7, 211.0] | 194.1 [185.4, 201.7] |
| Helpdesk | 5 | MAE | 440.3 [417.0, 463.4] | 380.7 [360.2, 401.2] | 155.9 [139.9, 171.2] | 113.5 [99.0, 129.0] |
| Helpdesk | 5 | RMSE | 463.3 [443.7, 482.4] | 401.8 [381.5, 424.6] | 181.2 [166.6, 196.3] | 143.5 [122.1, 164.7] |
| Helpdesk | 10 | MAE | 333.2 [333.2, 333.2] | 328.7 [328.7, 328.7] | 71.8 [71.8, 71.8] | 205.1 [205.1, 205.1] |
| Helpdesk | 10 | RMSE | 333.2 [333.2, 333.2] | 328.7 [328.7, 328.7] | 71.8 [71.8, 71.8] | 205.1 [205.1, 205.1] |
| Rabobank | All | MAE | 158.4 [156.9, 160.1] | 149.4 [147.9, 150.8] | 134.1 [131.8, 136.4] | 118.3 [115.6, 121.4] |
| Rabobank | All | RMSE | 168.0 [166.7, 169.3] | 175.6 [174.1, 177.3] | 165.2 [160.8, 169.8] | 164.0 [156.1, 173.3] |
| Rabobank | 2 | MAE | 166.5 [165.3, 167.8] | 167.9 [165.9, 169.8] | 134.6 [132.9, 136.5] | 94.8 [92.8, 97.0] |
| Rabobank | 2 | RMSE | 174.3 [173.3, 175.4] | 188.1 [185.3, 191.2] | 155.5 [152.9, 158.5] | 133.7 [122.8, 145.0] |
| Rabobank | 5 | MAE | 160.9 [159.3, 162.6] | 148.3 [145.1, 151.6] | 122.5 [119.5, 125.6] | 106.6 [103.8, 110.0] |
| Rabobank | 5 | RMSE | 170.2 [168.7, 171.6] | 181.4 [177.0, 186.1] | 156.1 [152.1, 160.3] | 149.5 [141.6, 158.6] |
| Rabobank | 10 | MAE | 151.5 [148.6, 154.4] | 152.8 [147.9, 158.0] | 141.0 [135.6, 146.8] | 146.0 [139.3, 153.3] |
| Rabobank | 10 | RMSE | 163.0 [160.6, 165.5] | 184.0 [176.4, 192.2] | 176.3 [168.3, 184.4] | 199.7 [181.2, 217.6] |

On Helpdesk, the forest never has a higher RMSE than another model in any sample, over all prefixes and
at lengths 2 and 5. Length 10 has one case, so there is nothing to resample.

On Rabobank at length 10, the forest has a higher RMSE than the global mean in 100% of the samples, than
the activity baseline in 96.5% and than Ridge in 99.9%. The reversal at later prefixes therefore does
not depend on which test cases were drawn. Over all prefixes, the forest has a higher RMSE than the
global mean in 18.5% and than Ridge in 35.3% of the samples, so its small overall RMSE advantage is not
reliable. Its MAE interval lies below those of the other three models. The samples vary the cases only,
not the boundaries of the split.

## Runtime

Time of the pipeline and of its stages (REQ-N12), measured on 25 December 2026 on commit `2bb9ded` in Docker
with the pinned versions, with `--memory 8g`, no limit on the CPU and no GPU. The host was an Apple M5 Pro with
18 cores, 24 GB of RAM, macOS 27.3.1 and Docker 29.9.3. Helpdesk is the median of three runs, Rabobank one run.
The measurement can be repeated with `checks/measure_stages.py`:

```bash
docker run --rm --memory 8g --user "$(id -u):$(id -g)" -v "$(pwd):/app" \
    spi-pipeline python -m checks.measure_stages config/helpdesk.yaml 3
```

| Part | Helpdesk | Rabobank |
|---|---:|---:|
| Loading and preprocessing | 0.03 s | 0.55 s |
| Prefix generation | 3.4 s | 71.6 s |
| Split | 5 ms | 0.07 s |
| Feature extraction | 0.06 s | 1.9 s |
| Saving and reloading the features | 0.10 s | 2.8 s |
| Training: mean baseline | 0.3 ms | 11 ms |
| Training: mean per last activity | 1.0 ms | 29 ms |
| Training: Ridge | 0.03 s | 1.1 s |
| Training: Random Forest | 4.3 s | 165 s |
| Predicting validation and test, all four models | 0.05 s | 0.59 s |
| **Whole pipeline command** (target: 15 and 60 minutes) | **9.2 s** | **237 s (4.0 min)** |
| Peak memory of the pipeline | 274 MB | 2,024 MB |
| One new case, loaded model: Ridge | 1.7 ms | 1.4 ms |
| One new case, loaded model: Random Forest | 5.0 ms | 4.7 ms |
| One new case, command line: Random Forest | 0.76 s | 0.82 s |

Both targets are met. The stages do not add up to the whole command, which also starts Python, writes the
tables and draws the plots. The Random Forest runs on one core (no `n_jobs` is set). A prediction takes
milliseconds with a loaded model and under a second from the command line, so the prototype can be used
interactively. A slower computer was not measured.

The hyperparameter search (`--tune`) has no target. It took 96 s on Helpdesk and 1,894 s (31.6 min) on
Rabobank, measured the same day on commit `0d596d2`.

## Test coverage

Line coverage of `python -m pytest --cov=src` in Docker on commit `2bb9ded`. REQ-N09 asks for at least 80%
in the first four modules.

| Module | Line coverage |
|---|---:|
| `labels.py` | 100% |
| `prefixes.py` | 100% |
| `split.py` | 96% |
| `features.py` | 93% |
| all of `src/` | 87% |

The tests of the prediction script start it as a separate process, which the coverage tool does not follow,
so it counts as 0%. Without this file, `src/` has 97%.

## Mean values for activities in datasets

These tables describe the whole data sets: each value is the mean remaining time of all prefixes with
that last activity, from the training, validation **and test** sets (without the removed unfinished
cases). They are for description only. No model uses them; the activity baseline computes its means
from the training prefixes only.

### Helpdesk

|last_activity        |remaining_time (hours)    |
|---------------------|------------------|
|Assign seriousness   |972.9150738965803 |
|Closed               |117.75122549019609|
|Create SW anomaly    |949.5208712121213 |
|DUPLICATE            |1035.275          |
|INVALID              |526.4322222222222 |
|Insert ticket        |980.6987986704653 |
|RESOLVED             |526.4322222222222 |
|Require upgrade      |738.9123063200815 |
|Resolve SW anomaly   |573.5700854700855 |
|Resolve ticket       |709.1625904502464 |
|Schedule intervention|840.4373333333333 |
|Take in charge ticket|852.2166959671465 |
|VERIFIED             |788.8469444444445 |
|Wait                 |791.6859792980753 |

### Rabobank

|last_activity        |remaining_time (hours)|
|---------------------|------------------|
|Affected CI Change   |368.30188290086494|
|Analysis/Research    |455.7080916806959 |
|Assignment           |183.23028814540015|
|Callback Request     |203.0274116161616 |
|Caused By CI         |19.114575682772138|
|Closed               |41.12465043967766 |
|Communication with customer|216.43183351803967|
|Communication with vendor|233.68030282935456|
|Contact Change       |70.99702222222223 |
|Description Update   |161.33179375674217|
|Dial-in              |5.0616666666666665|
|External Vendor Assignment|166.0958840954724 |
|External Vendor Reassignment|68.49668091168091 |
|External update      |12.850616549761106|
|Impact Change        |208.23367595736653|
|Incident reproduction|158.92744791666667|
|Mail to Customer     |12.531521354733405|
|Notify By Change     |103.97430749354005|
|OO Response          |1622.6008333333334|
|Open                 |96.05165664702518 |
|Operator Update      |210.82033187873222|
|Pending vendor       |110.01529650278763|
|Problem Closure      |270.9094547325103 |
|Problem Workaround   |174.01707739791073|
|Quality Indicator    |72.4210384854128  |
|Quality Indicator Fixed|39.62064119795975 |
|Quality Indicator Set|39.492080707125275|
|Reassignment         |219.57055311763165|
|Referred             |304.6512072649573 |
|Reopen               |169.2675034196128 |
|Resolved             |47.424893705635235|
|Service Change       |388.08998620961387|
|Status Change        |142.09350437640128|
|Update               |186.2363719786382 |
|Update from customer |630.9363787681631 |
|Urgency Change       |201.31793015214384|
|Vendor Reference     |96.8942748119213  |
|Vendor Reference Change|442.3136877394636 |
|alert stage 1        |805.4970280235989 |

## Overfitting and underfitting analysis

Training and validation MAE and RMSE were computed for every
hyperparameter configuration during the grid search. Each candidate
was fitted once on the training set and evaluated on both sets.
Only validation MAE was used for hyperparameter selection.
The test set was excluded from the search.

For each dataset, three Ridge Regression and 24 Random Forest
configurations were evaluated using seed 42. The complete results
are available in `artifacts/tuning_results_helpdesk.csv` and
`artifacts/tuning_results_rabobank.csv`.

The generalization gap is defined as the difference between the
validation error and the training error:

$$
\mathrm{Gap} = \mathrm{Error}_{validation} - \mathrm{Error}_{train}
$$

A positive gap indicates a higher error on the validation set.
A large positive gap can indicate overfitting, whereas high errors
on both sets can indicate underfitting. Differences in the distributions
of the two sets also influence the gap.

### Selected configurations

The following table shows the training and validation errors of the
configurations selected by the grid search. All values are in hours.
The gaps are calculated before rounding. Ridge values on Rabobank can differ by about 0.03 h.

| Dataset | Model | Train MAE | Validation MAE | MAE gap | Train RMSE | Validation RMSE | RMSE gap |
|---|---|---:|---:|---:|---:|---:|---:|
| Helpdesk | Ridge | 161.32 | 164.04 | 2.72 | 189.92 | 192.71 | 2.78 |
| Helpdesk | Random Forest | 148.75 | 156.52 | 7.77 | 176.43 | 187.30 | 10.87 |
| Rabobank | Ridge | 230.04 | 132.72 | -97.31 | 534.18 | 163.23 | -370.96 |
| Rabobank | Random Forest | 203.20 | 117.61 | -85.58 | 467.07 | 164.16 | -302.91 |

Both selected models show relatively small positive generalization
gaps on Helpdesk. On Rabobank, training errors exceed validation
errors for all 27 evaluated configurations. 

### Selected values at the edges of the grid

Every value chosen by the search is the smallest or the largest value of its grid, on both logs.

| Parameter | Grid | Helpdesk | Rabobank |
|---|---|---|---|
| Ridge `alpha` | 0.1, 10, 100 | 100 (largest) | 0.1 (smallest) |
| `n_estimators` | 100, 200 | 200 (largest) | 200 (largest) |
| `max_depth` | 5, 10 | 10 (largest) | 10 (largest) |
| `min_samples_leaf` | 2, 5, 10 | 2 (smallest) | 10 (largest) |
| `max_features` | 0.5, 1.0 | 0.5 (smallest) | 1.0 (all features) |

A wider grid could therefore give a lower validation error, except for `max_features` 1.0, which already
uses all features. For Ridge on Rabobank the choice hardly matters for the MAE, which stays between
132.72 h and 132.78 h. The grids were not extended, so the selected models are the best of the tried
configurations and not proven optima.

### Helpdesk

For Ridge Regression, increasing the regularization parameter reduces
the generalization gap and improves validation performance.

| Alpha | Train MAE | Validation MAE | MAE gap | Train RMSE | Validation RMSE | RMSE gap |
|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 147.70 | 175.02 | 27.31 | 180.40 | 210.34 | 29.94 |
| 10 | 153.51 | 168.00 | 14.48 | 183.29 | 198.91 | 15.62 |
| 100 | 161.32 | 164.04 | 2.72 | 189.92 | 192.71 | 2.78 |

Increasing alpha from 0.1 to 100 raises training MAE by 13.62 h
but reduces validation MAE by 10.97 h. The MAE gap decreases from
27.31 h to 2.72 h. This suggests that weaker regularization allows
the model to fit patterns in the training data that generalize
less well to the validation set.

The strongest regularization evaluated in the grid search
(alpha = 100) achieves the lowest validation MAE and RMSE.
Since 100 is the largest alpha tested, extending the grid beyond 100
could further improve validation performance.

For Random Forest, the following values are averaged over the
12 configurations evaluated at each maximum tree depth.

| Maximum depth | Train MAE | Validation MAE | MAE gap | Train RMSE | Validation RMSE |
|---:|---:|---:|---:|---:|---:|
| 5 | 161.35 | 157.64 | -3.71 | 190.31 | 188.16 |
| 10 | 149.43 | 156.84 | 7.40 | 177.63 | 187.57 |

Increasing the maximum tree depth from 5 to 10 reduces training
MAE by approximately 11.92 h, while validation MAE improves by
only 0.81 h. The additional model complexity therefore improves
the fit to the training data considerably more than it improves
validation performance.

The selected Random Forest has a larger generalization gap than
Ridge but achieves lower validation MAE and RMSE. The results
suggest a limited degree of overfitting without a substantial
loss of validation accuracy.

### Rabobank

On Rabobank, both models have substantially higher training than
validation errors. To investigate this difference, the distribution
of the remaining-time targets was compared across the training
and validation feature tables.

| Statistic | Training | Validation |
|---|---:|---:|
| Number of prefixes | 286,231 | 45,295 |
| Mean remaining time (h) | 195.15 | 46.53 |
| Median remaining time (h) | 24.98 | 5.67 |
| 95th percentile (h) | 856.88 | 196.24 |
| 99th percentile (h) | 3001.05 | 357.27 |
| Maximum remaining time (h) | 9096.41 | 627.05 |

The Rabobank validation window spans about 26 days, from 31 January
to 26 February 2014. Under REQ-F15, the split excludes cases that
are still running when the test period begins. This removed 778
validation cases (see `artifacts/split_rabobank.json`). Each retained
case must fit within the window, so the remaining time at any prefix
is bounded by the time from that prefix to the start of the test period.

The longest observed validation target is 627.05 h, close to the full
window of 630.59 h. Training targets reach 9,096.41 h, and even their
95th percentile exceeds the validation maximum. Excluding such long
targets from validation helps explain why both models have lower
validation than training errors, particularly for RMSE, which gives
more weight to large errors.

For Ridge Regression, changing alpha from 0.1 to 100 has little
effect on validation MAE, which ranges from 132.72 h to 132.78 h.
The model is therefore relatively insensitive to the evaluated
regularization parameters in terms of validation MAE.

For Random Forest, the mean errors across all configurations
at each maximum tree depth are shown below.

| Maximum depth | Train MAE | Validation MAE | MAE gap | Train RMSE | Validation RMSE |
|---:|---:|---:|---:|---:|---:|
| 5 | 221.49 | 126.30 | -95.19 | 502.26 | 159.21 |
| 10 | 202.59 | 118.18 | -84.41 | 463.07 | 161.42 |

Increasing the maximum tree depth improves validation MAE for
all 12 combinations of the remaining hyperparameters. This suggests
that shallower trees may underfit patterns relevant to reducing
absolute prediction errors.

However, average validation RMSE increases from 159.21 h to
161.42 h. The deeper trees improve average absolute prediction
accuracy while performing less well according to the metric that
penalizes large errors more strongly.

### Limitations

On Rabobank, tuning by validation MAE cannot assess how well a
configuration predicts remaining times above 627.05 h because the
validation set contains no such targets.

Consequently, a negative generalization gap does not establish
the absence of overfitting. Similarly, a large training error alone
is insufficient to establish underfitting.

The results provide the clearest evidence of potential overfitting
for weakly regularized Ridge Regression on Helpdesk. On Rabobank,
the differences between the target distributions limit the conclusions
that can be drawn from the generalization gap alone.

## Test Set Isolation

The test set is reserved exclusively for final evaluation.

- Feature encoders are fitted on the training set only.
- Model selection and hyperparameter tuning use training
  and validation data only.
- Hyperparameters are selected based on validation MAE.
- The test set is excluded from the tuning process.
- Final performance is reported using MAE and RMSE.

See also the [assessment note](test-set-isolation.md).

## Model interpretability

Ridge Regression was selected for the feature importance analysis because
its predictions can be directly interpreted through its coefficients.

The coefficients are extracted from the fitted models using `src/explain.py`.
Feature names are obtained from the fitted preprocessor to preserve the
mapping between the transformed features and their corresponding coefficients.
No additional model fitting is performed.

The complete results are stored in:

- `artifacts/feature_importance_ridge_helpdesk.csv`
- `artifacts/feature_importance_ridge_rabobank.csv`

The tables can be reproduced from the saved models by first running the pipeline:

```bash
python -m src.pipeline config/helpdesk.yaml
python -m src.pipeline config/rabobank.yaml
```

And then running the feature importance script:

```bash
python -m src.explain
```

### Interpretation of coefficients

Ridge Regression predicts the remaining time as a linear combination of
the transformed input features:

$$
\hat{y} = \beta_0 + \sum_{j=1}^{p} \beta_j x_j
$$

A positive coefficient increases the predicted remaining time as the
corresponding feature increases, while a negative coefficient decreases
it, holding all other transformed features constant.

Numeric features and activity counts are scaled using `StandardScaler`.
Their coefficients therefore represent the change in predicted remaining
time in hours associated with an increase of one training-set standard
deviation in the respective feature.

Categorical features are one-hot encoded. Their coefficients represent
the contribution of the corresponding category to the prediction when
its indicator is active. The difference between two coefficients of the
same categorical feature describes the change in prediction when switching
between these categories, holding the remaining features constant.

Features are ranked by the absolute magnitude of their coefficients.
The original signs are retained to indicate the direction of their
contribution.

### Helpdesk

The fitted Ridge model contains 377 transformed features and uses
a regularization parameter of alpha = 100.

The five largest coefficients by absolute magnitude are:

| Feature | Coefficient (h) | Absolute coefficient (h) |
|---|---:|---:|
| `numeric__elapsed_time` | -160.49 | 160.49 |
| `category__customer_Value 92` | 72.20 | 72.20 |
| `category__customer_Value 28` | 51.80 | 51.80 |
| `category__customer_Value 11` | -50.56 | 50.56 |
| `category__customer_Value 66` | 46.12 | 46.12 |

Elapsed time has the largest absolute coefficient. An increase of one
standard deviation in elapsed time (215.20 h) decreases the predicted
remaining time by 160.49 h, holding the other features constant.
This is consistent with the expectation that cases which have already
progressed further may require less time to complete.

Customer-specific features also contribute substantially to the
predictions. For example, the difference between the coefficients of
`Value 92` and `Value 11` is 122.76 h. For otherwise identical feature
values, the model predicts a longer remaining time for the former.

The coefficients of `time_since_previous` (-7.88 h) and `prefix_length`
(-6.81 h) are considerably smaller. Among these temporal and progress
features, the model assigns the largest weight to elapsed time.

### Rabobank

The fitted Ridge model contains 86 transformed features and uses
a regularization parameter of alpha = 0.1.

The five largest coefficients by absolute magnitude are:

| Feature | Coefficient (h) | Absolute coefficient (h) |
|---|---:|---:|
| `category__last_activity_alert stage 1` | 1124.98 | 1124.98 |
| `category__last_activity_OO Response` | 543.90 | 543.90 |
| `category__last_activity_Resolved` | -405.23 | 405.23 |
| `category__last_activity_Affected CI Change` | 281.14 | 281.14 |
| `category__last_activity_Problem Workaround` | -242.76 | 242.76 |

All five features correspond to the last observed activity.
The model assigns positive coefficients to activities such as
`alert stage 1` and `OO Response`, whereas `Resolved` has a large
negative coefficient. This indicates that the current process state
plays an important role in the model's predictions.

However, some activities with large coefficients occur infrequently.
Among the 286,231 training prefixes, only 113 end with `alert stage 1`
and 29 with `OO Response`. Their coefficients should therefore be
interpreted with caution, as they are estimated from relatively few
observations.

In contrast to Helpdesk, elapsed time has a positive coefficient
(44.61 h). An increase of one standard deviation in elapsed time
(388.04 h) increases the predicted remaining time by 44.61 h,
holding the other features constant. One possible explanation is that
long-running cases also tend to require more time to complete.

### Limitations

The coefficient analysis describes how the fitted models use the
available features. It does not establish causal relationships. Additionally,
the coefficients might differ by a few hours when run on different machines.

Several factors limit the interpretation of coefficient magnitudes:

- Numeric features are standardized, whereas one-hot encoded features
  remain binary. Their coefficient magnitudes are therefore not directly
  comparable as measures of feature importance.
- Correlated features, such as elapsed time, prefix length and activity
  counts, can share predictive information. Ridge regularization can
  distribute their weights across multiple coefficients.
- Rare categories may have large coefficients while contributing to
  relatively few predictions.
- The two models use different regularization parameters, which limits
  the direct comparison of coefficient magnitudes across datasets.

Consequently, a large absolute coefficient does not necessarily imply
a large contribution to the overall predictive accuracy.

## Sensitivity to random seeds

To assess the stability of Random Forest predictions, the training
and evaluation were repeated with seven different random seeds
(42, 0, 1, 7, 64, 100 and 2026). Seed 42 is the reference seed used
throughout the project.

To reproduce these results, keep `seed: 42` and `sensitivity_seeds` in
`config/pipeline.yaml`. The configured `seed` always runs first, followed by
the other seeds of the list in their order.

The selected hyperparameters, preprocessing steps, training and
validation sets were kept fixed across all runs. Only the random
state of the Random Forest regressor was changed. This isolates
the influence of randomness in model training, including bootstrap
sampling and feature selection.

Each model was trained on the training set and evaluated on the
validation set. The test set was excluded from the experiment.

The analysis can be reproduced using the previously generated
feature tables by running:

```bash
python -m src.sensitivity
```

The individual results and summary statistics are saved in
`artifacts/sensitivity_results_<dataset>.csv` and
`artifacts/sensitivity_summary_<dataset>.csv`.

### Results across seeds

The following table shows the validation MAE and RMSE in hours
for each seed. The validation sets contain 2,127 prefixes for
Helpdesk and 45,295 prefixes for Rabobank.

| Seed | Helpdesk MAE | Helpdesk RMSE | Rabobank MAE | Rabobank RMSE |
|---:|---:|---:|---:|---:|
| 42 (reference) | 156.52 | 187.30 | 117.61 | 164.16 |
| 0 | 156.56 | 187.46 | 117.58 | 163.64 |
| 1 | 156.21 | 187.14 | 117.62 | 164.17 |
| 7 | 156.04 | 187.08 | 117.73 | 164.30 |
| 64 | 156.31 | 187.26 | 117.66 | 163.89 |
| 100 | 156.40 | 187.28 | 117.46 | 163.26 |
| 2026 | 156.42 | 187.30 | 117.67 | 164.00 |

The reference run reproduces the Random Forest validation results
reported in the evaluation section. Both metrics remain close to
their respective means across all seven runs.

### Variation across runs

The following table summarises the mean, sample standard deviation,
minimum, maximum and range of each metric across the seven seeds.
All values are in hours and are calculated before rounding.

| Dataset | Metric | Mean | Std | Min | Max | Range |
|---|---|---:|---:|---:|---:|---:|
| Helpdesk | MAE | 156.35 | 0.18 | 156.04 | 156.56 | 0.52 |
| Helpdesk | RMSE | 187.26 | 0.12 | 187.08 | 187.46 | 0.37 |
| Rabobank | MAE | 117.62 | 0.08 | 117.46 | 117.73 | 0.27 |
| Rabobank | RMSE | 163.92 | 0.36 | 163.26 | 164.30 | 1.04 |

On Helpdesk, the difference between the lowest and highest MAE
is 0.52 h, while the RMSE varies by 0.37 h. Both metrics show
little variation relative to their mean values.

On Rabobank, MAE is particularly stable, with a standard deviation
of 0.08 h and a range of 0.27 h. RMSE shows the largest variation
observed in the experiment, with a standard deviation of 0.36 h
and a range of 1.04 h. This suggests that changes in the random
seed have a greater influence on the magnitude of larger prediction
errors than on the average absolute error.

### Influence on model comparison

To determine whether the choice of seed affects the model ranking,
the range of Random Forest validation errors was compared with the
validation errors of Ridge Regression and both mean-based predictors.

| Dataset | Metric | Mean baseline | Mean per last activity | Ridge | Random Forest range |
|---|---|---:|---:|---:|---:|
| Helpdesk | MAE | 208.52 | 200.06 | 164.04 | 156.04–156.56 |
| Helpdesk | RMSE | 263.74 | 247.61 | 192.71 | 187.08–187.46 |
| Rabobank | MAE | 159.08 | 149.71 | 132.72 | 117.46–117.73 |
| Rabobank | RMSE | 167.98 | 175.07 | 163.23 | 163.26–164.30 |

On Helpdesk, Random Forest outperforms Ridge Regression and both
baselines in terms of MAE and RMSE for all seven seeds. Even its
highest observed MAE is 7.49 h lower than that of Ridge Regression.

On Rabobank, Random Forest consistently achieves the lowest MAE.
Its highest observed MAE is 14.99 h lower than that of Ridge
Regression. However, Ridge Regression achieves a lower RMSE than
Random Forest for all seven seeds.

The smallest gap in Rabobank validation RMSE occurs at seed 100.
Random Forest scores 163.26 h and Ridge Regression scores 163.23 h.
Using the unrounded scores, Ridge leads by only 0.033 h (about two minutes).

Overall, the choice of random seed does not change the model
ranking for either metric on either dataset within the evaluated
set of seeds.

### Limitations

The experiment measures sensitivity to randomness in Random Forest
training under fixed hyperparameters and a fixed chronological split.
It does not assess sensitivity to alternative split boundaries,
changes in the underlying process or different training samples.

This validation-only analysis does not show whether the mean baseline's
lower Rabobank test RMSE at later prefixes holds across samples of cases.
That is checked in [Test errors over samples of cases](#test-errors-over-samples-of-cases).

Seven seeds provide an empirical estimate of the observed variation.
The results do not establish that the model ranking will remain
unchanged for every possible seed. In particular, the small difference
in validation RMSE between Ridge Regression and Random Forest on
Rabobank should be interpreted with caution.
