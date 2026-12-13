# supervised-process-intelligence
## Requirements

- Python 3.12
- Install the dependencies with `pip install -r requirements.txt`

## Data

The raw logs are stored in `data/`. The Helpdesk log is included in the repository, so
it needs no separate download.

**Helpdesk** (`data/help-desk-log.csv`): "Dataset belonging to the help desk log of an Italian Company",
M. Polato, 4TU.ResearchData, 2017, DOI 10.4121/uuid:0c60edf1-6f83-4e75-9367-4c63b3e9d5bb.
Original file name `finale.csv`. MD5: `a91d74377c55be5cbdfda05dae69db30`.
4,580 cases, 21,348 events, 14 activities. The code never modifies the raw file.

**Rabobank** (`data/Detail_Incident_Activity.csv`): "BPI Challenge 2014: Activity log for incidents",
B. van Dongen, 4TU.ResearchData, 2014, DOI 10.4121/uuid:86977bac-f874-49cf-8337-80f26bf5d2ef
(incident activity log of Rabobank Group ICT). This log is not in the repository (39 MB).
Download `Detail_Incident_Activity.csv` from the DOI page (https://doi.org/10.4121/uuid:86977bac-f874-49cf-8337-80f26bf5d2ef),
put it into `data/` without changing it and check the MD5: `afecd95a464271b97c745f361d3516af`.
46,616 cases, 466,737 events, 39 activities (the same numbers as in the requirements
document). Use the configuration `config/rabobank.yaml` instead of `config/helpdesk.yaml`:

    python -m src.explore config/rabobank.yaml
    python -m src.pipeline config/rabobank.yaml

The file has no resource column, so the column "Assignment Group" (the team) is used as the
resource. The pipeline takes about 4 minutes and 2 GB of memory on a laptop (see [Runtime](#runtime)).
The git ignore file keeps the raw log out of the repository.

A new log needs only a new configuration file. If a CSV file uses another separator than
",", set it with `csv_separator` (the Rabobank file uses ";").


## Usage

Run all commands from the repository root with the dependencies installed.

Run the tests (some of them read `data/help-desk-log.csv`):

    python -m pytest

Measure the line coverage of the tests with `pytest-cov` (REQ-N09). The requirement is at
least 80% for each of `labels.py`, `prefixes.py`, `split.py` and `features.py`; the column
"Cover" shows it per module and "Missing" lists the lines that no test runs:

    python -m pytest --cov=src --cov-report=term-missing

Check the code style with Ruff. The same check runs on every pull request, and a
pull request with style errors cannot be merged:

    ruff check .

Compute the descriptive statistics of a log: the numbers of cases, events, activities and
variants, and the mean, median and maximum case duration (the time between the first and the
last event of a case). The result is printed and saved to `artifacts/statistics_<name>.json`.
The durations use the time unit of `config/pipeline.yaml` (hours by default) and the file
states it in `time_unit`. Run it for each log:

    python -m src.explore config/helpdesk.yaml
    python -m src.explore config/rabobank.yaml

The second command needs the Rabobank log in `data/` (see the Data section).

### Run the pipeline

Run either dataset with its saved hyperparameters:

    python -m src.pipeline config/rabobank.yaml

    python -m src.pipeline config/helpdesk.yaml

It builds the prefixes with their remaining time in the chosen units
(hours by default or days), splits the cases by start time and saves
the raw feature tables for each partition. The pipeline then reloads
these tables, fits all four models on the training data and prints MAE and
RMSE for the validation and test sets.

It writes these files to `artifacts/` (change the folder with `--output`):

- `results_<name>.csv`: the errors per model and set
- `predictions_<name>.csv`: the true and predicted remaining time of each validation and test prefix
- `split_<name>.json`: which case is in which set
- `features_<name>_train.csv`: raw training features and remaining times
- `features_<name>_validation.csv`: raw validation features and remaining times
- `features_<name>_test.csv`: raw test features and remaining times

Each row in a feature table represents one prefix and contains its case
identifier, prefix length, extracted features and remaining time.
Activity counts are stored as JSON dictionaries and restored when
the tables are loaded.

All imputers, encoders and scalers are fitted exclusively on the
reloaded training features. The fitted preprocessing steps are reused
unchanged for validation, test and new data. Case identifiers and
remaining times are excluded from the model input.

The mean baseline predicts the average remaining time across training prefixes.
The activity baseline uses the training mean for the last observed activity
and falls back to the global training mean for unseen activities.
Ridge fits a linear model with an L2 penalty and scaled numeric features.
Random Forest averages predictions from decision trees and uses unscaled numeric features.

`config/pipeline.yaml` defines the split, seed and default model parameters.
The dataset YAML can override individual values under `hyperparameters.ridge`
and `hyperparameters.random_forest`. Omitted values retain their defaults.

The same command also writes these test-set evaluation files:
- `errors_by_length_<name>.csv`: MAE and RMSE in a chosen time unit at each exact length in
  `evaluation.prefix_lengths` (default 2, 5, 10). Length 2 means exactly two observed
  events. An absent length has count zero and blank metrics.
- `errors_by_length_<name>.png`: MAE and RMSE by prefix length for all four models.
- `actual_vs_predicted_<name>.png`: actual versus predicted remaining time for all
  test prefixes. The dashed diagonal represents exact predictions.
- `signed_error_by_length_<name>.csv`: the mean signed error (predicted minus actual remaining
  time) of the test prefixes for each model and each prefix length, with the number of prefixes.
  A positive value means the model predicts too much time, a negative value too little.
- `signed_error_by_activity_<name>.csv`: the same table for each last activity of the prefix.

Use `results_<name>.csv` for metrics across all prefix lengths.
### Mean values for activities in datasets
These tables describe the whole data sets: each value is the mean remaining time of all prefixes with
that last activity, from the training, validation **and test** sets (without the removed unfinished
cases). They are for description only. No model uses them; the activity baseline computes its means
from the training prefixes only.

#### Helpdesk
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
#### Rabobank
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

### Hyperparameter search

To repeat the search for either dataset, run the corresponding command:

    python -m src.pipeline config/helpdesk.yaml --tune
    python -m src.pipeline config/rabobank.yaml --tune

The search uses the defaults and `grid_search` in `config/pipeline.yaml`.
Each dataset has 27 candidates across two models:

- Ridge tries `alpha` values of 0.1, 10 and 100.
- Random Forest tries all 24 combinations of `n_estimators` (100, 200),
  `max_depth` (5, 10), `min_samples_leaf` (2, 5, 10) and
  `max_features` (0.5, 1.0), with `min_samples_split=2`.

Each candidate is fitted on training prefixes. For each model, the search
selects the lowest validation MAE because it measures the average absolute
error in the chosen time unit. RMSE gives more weight to large errors.
The search skips test features and final evaluation.

The output directory contains `tuning_results_<name>.csv` with validation
MAE and RMSE per candidate and `best_params_<name>.json` with the selected
parameters. To use a new selection, copy the contents of `best_params` into
`hyperparameters` in the dataset YAML and rerun without `--tune`.
The CLI leaves the YAML files unchanged.

Please put the found hyperparameters into the corresponding configuration file to evaluate the models.
 
### Evaluation results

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

### Random seed

All randomness uses the seed in `config/pipeline.yaml` (`seed: 42`). Read it with
`src.seed.load_seed()` and apply it with `src.seed.set_seed(seed)` at the start of a run.

## Documentation
Automatically generated documentation could be found at https://kiarash6k.github.io/supervised-process-intelligence/src/evaluate.html#save_evaluation 
## Docker

Build the image:

    docker build -t spi-pipeline .

The raw logs are not part of the image, so mount `data/` into the container. Run the
test suite inside it:

    docker run --rm -v "$(pwd)/data:/app/data" spi-pipeline

Run the pipeline. The second mount keeps the output files on your computer:

    docker run --rm -v "$(pwd)/data:/app/data" -v "$(pwd)/artifacts:/app/artifacts" \
        spi-pipeline python -m src.pipeline config/helpdesk.yaml

### Runtime

Time of the complete pipeline from the raw log to the result files (REQ-N12). It was measured
in Docker as described above, with the Docker memory limit at about 8 GB and no limit on the CPU,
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
### Using precompiled models

Run the pipeline first, it saves the models under `artifacts/models/`. A saved model then predicts the
remaining time of running cases. The arguments are the model file, the input file (`.csv` or `.json`,
in lower case) and the output **folder**:

    python -m src.predict_remaining_time <model file> <input file> <output folder>

A CSV log gives one prediction per case, every case is treated as running:

    python -m src.predict_remaining_time artifacts/models/helpdesk/random_forest.joblib tests/data/test_multiple_helpdesk_cases.csv artifacts

A JSON file describes one running case as the list of its events:

    python -m src.predict_remaining_time artifacts/models/helpdesk/random_forest.joblib tests/data/test_helpdesk_case.json artifacts

```json
[
  {"Case ID": "Case 1", "Activity": "Assign seriousness", "Resource": "Value 1",
   "Complete Timestamp": "2012/10/09 14:50:17.000", "customer": "Value 1", "product": "Value 1",
   "responsible_section": "Value 1", "support_section": "Value 1"}
]
```

The result is written to `predictions.csv` in the output folder, with the case, the number of events,
the time unit and the predicted remaining time. For invalid input the script prints a message and
writes no predictions.

The input must come from the same dataset as the model, with the same column names (JSON keys) and date
format:

- Helpdesk models: `Case ID`, `Activity`, `Resource`, `Complete Timestamp` (`2012/10/09 14:50:17.000`),
  `customer`, `product`, `responsible_section`, `support_section`. CSV separator `,`.
- Rabobank models (`artifacts/models/rabobank/`): `Incident ID`, `IncidentActivity_Type`, `DateStamp`
  (`05-02-2014 09:00:00`, day first), `Assignment Group`. CSV separator `;`.

### Prefix generation

For a case containing n events, the pipeline generates
prefixes of lengths k to n − 1, where k is the minimum
prefix length configured in `config/pipeline.yaml`.

```yaml
prefixes:
  min_length: 1
```

By default, every incomplete, non-empty prefix is retained.
The complete case is always excluded.

Increasing `min_length` allows predictions to start only
after a specified number of events has been observed.
Cases with at most `min_length` events produce no prefixes.

### Time units

All durations, time-based features, predictions and
evaluation metrics use a single configurable time unit
defined in `config/pipeline.yaml`.

```yaml
time_unit: hours
```

Supported values are `hours` (default) and `days`.

Hours are used by default because they provide an
interpretable scale for both short-running and multi-day
cases while avoiding small fractional values for processes
lasting less than one day.

The selected unit is explicitly stated in exported tables
and plot labels.

### Test Set Isolation

The test set is reserved exclusively for final evaluation.

- Feature encoders are fitted on the training set only.
- Model selection and hyperparameter tuning use training
  and validation data only.
- Hyperparameters are selected based on validation MAE.
- The test set is excluded from the tuning process.
- Final performance is reported using MAE and RMSE.

### Model Persistence

Both commands save `mean_baseline.joblib`, `mean_per_last_activity.joblib`,
`ridge.joblib` and
`random_forest.joblib` under `<output>/models/<dataset-config-stem>/`.
For example, `config/helpdesk.yaml` produces `artifacts/models/helpdesk/`
by default. Reusing the same output directory and filename stem replaces
the previous models, even if the YAML files are in different folders.

With `--tune`, the pipeline refits the selected configurations on training
prefixes only and saves them alongside both baselines. A regular run
uses the shared defaults plus dataset YAML overrides. It does not read
the previous tuning report. Copy the selected parameters as described
above before evaluating them.

Each `.joblib` artifact contains:

- The fitted model.
- The training configuration.
- The fitted preprocessing steps, where applicable, including
  feature encoding, imputation and numerical scaling.

The loaded model accepts feature tables with the same schema
used during training, without refitting the preprocessing steps.

Only load model artifacts from trusted sources.