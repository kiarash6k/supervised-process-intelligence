# Results

Measured results of the pipeline on both data sets.

## Evaluation results

The following values come from `results_helpdesk.csv` and `results_rabobank.csv`
with seed 42. Each prefix has equal weight. Both metrics are in hours and
lower values are better. "Activity" is the mean per last activity baseline. On another platform,
for example in Docker, the Random Forest values can differ by about 0.1 h.

| Dataset | Split | Prefixes | Mean MAE | Mean RMSE | Activity MAE | Activity RMSE | Ridge MAE | Ridge RMSE | Forest MAE | Forest RMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Helpdesk | validation | 2,127 | 208.52 | 263.74 | 200.06 | 247.61 | 164.04 | 192.71 | 156.52 | 187.30 |
| Helpdesk | test | 2,695 | 303.09 | 358.43 | 277.90 | 319.74 | 172.76 | 198.85 | 147.42 | 177.99 |
| Rabobank | validation | 45,295 | 159.08 | 167.98 | 149.71 | 175.07 | 132.72 | 163.23 | 117.61 | 164.16 |
| Rabobank | test | 51,432 | 158.46 | 168.04 | 149.37 | 175.64 | 134.04 | 165.16 | 118.29 | 163.85 |

Random Forest achieved the lowest test MAE and test RMSE on both datasets. On Rabobank its RMSE
(163.85 h) is only slightly lower than that of Ridge (165.16 h) and the mean baseline (168.04 h).
The activity baseline has a lower test MAE than the mean baseline on both datasets, but a higher
test RMSE on Rabobank (175.64 h).

The Rabobank test results vary by prefix length. At length 2, Random Forest
had a lower RMSE than the mean baseline (133.59 vs 174.31 h). At length 10,
the order reversed (199.44 vs 163.07 h). These groups contain different
sets of cases because only longer cases reach length 10.

## Runtime

Time of the complete pipeline from the raw log to the result files (REQ-N12). It was measured
in Docker as described in the [README](../README.md#docker), with the Docker memory limit at about 8 GB and no limit on the CPU,
on `master` at commit `e405150` (9 December 2026). The host was an Apple M5 Pro with 18 cores and
24 GB of RAM, without GPU. The time is the wall time of the command inside the container and the
memory is its peak memory:

| Command | Wall time | Peak memory | Target |
|---|---:|---:|---|
| `python -m src.pipeline config/helpdesk.yaml` | 10 s | 273 MB | at most 15 min |
| `python -m src.pipeline config/rabobank.yaml` | 260 s (4.3 min) | 2,026 MB | at most 60 min |
| `python -m src.pipeline config/helpdesk.yaml --tune` | 77 s | 262 MB | none |
| `python -m src.pipeline config/rabobank.yaml --tune` | 1,746 s (29.1 min) | 2,024 MB | none |

Both targets are met. The Helpdesk time is the median of three runs (9.5 s, 9.6 s, 10.0 s), the other
times are single runs. The Random Forest runs on one core (no `n_jobs` is set). A slower laptop was
not measured. Measure again after changes to the models.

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

|last_activity        |remaining_time    |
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

This validation-only analysis leaves open whether the mean baseline's
lower Rabobank test RMSE at later prefixes holds across samples of cases,
a question addressed in [#115](https://github.com/kiarash6k/supervised-process-intelligence/issues/115).

Seven seeds provide an empirical estimate of the observed variation.
The results do not establish that the model ranking will remain
unchanged for every possible seed. In particular, the small difference
in validation RMSE between Ridge Regression and Random Forest on
Rabobank should be interpreted with caution.