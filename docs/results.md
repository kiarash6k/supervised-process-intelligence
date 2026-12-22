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
| Rabobank | validation | 45,295 | 159.08 | 167.98 | 149.71 | 175.07 | 132.72 | 163.21 | 117.61 | 164.16 |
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