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
resource. The pipeline takes about one minute and 2.5 GB of memory on a laptop.
The git ignore file keeps the raw log out of the repository.

A new log needs only a new configuration file. If a CSV file uses another separator than
",", set it with `csv_separator` (the Rabobank file uses ";").


## Usage

Run all commands from the repository root with the dependencies installed.

Run the tests (some of them read `data/help-desk-log.csv`):

    python -m pytest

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

From the raw log to the errors of the mean baseline and the Ridge model:

    python -m src.pipeline config/helpdesk.yaml

It builds the prefixes with their remaining time in the chosen units
(hours by default or days), splits the cases by start time and saves
the raw feature tables for each partition. The pipeline then reloads
these tables, fits both models on the training data and prints MAE and
RMSE for the validation and test sets.

It writes these files to `artifacts/` (change the folder with `--output`):

- `results_<name>.csv`: the errors per model and set
- `predictions_<name>.csv`: the true and predicted remaining time of every prefix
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

The split shares, the Ridge `alpha` and the seed are set in `config/pipeline.yaml`.
The same command also writes these test-set evaluation files:
- `errors_by_length_<name>.csv`: MAE and RMSE in a chosen time unit at each exact length in
  `evaluation.prefix_lengths` (default 2, 5, 10). Length 2 means exactly two observed
  events. An absent length has count zero and blank metrics.
- `errors_by_length_<name>.png`: MAE and RMSE by prefix length for both models.
- `actual_vs_predicted_<name>.png`: actual versus predicted remaining time for all
  test prefixes. The dashed diagonal represents exact predictions.
- `signed_error_by_length_<name>.csv`: the mean signed error (predicted minus actual remaining
  time) of the test prefixes for each model and each prefix length, with the number of prefixes.
  A positive value means the model predicts too much time, a negative value too little.
- `signed_error_by_activity_<name>.csv`: the same table for each last activity of the prefix.

Use `results_<name>.csv` for metrics across all prefix lengths.

### Random seed

All randomness uses the seed in `config/pipeline.yaml` (`seed: 42`). Read it with
`src.seed.load_seed()` and apply it with `src.seed.set_seed(seed)` at the start of a run.


## Docker

Build the image:

    docker build -t spi-pipeline .

The raw logs are not part of the image, so mount `data/` into the container. Run the
test suite inside it:

    docker run --rm -v "$(pwd)/data:/app/data" spi-pipeline

Run the pipeline. The second mount keeps the output files on your computer:

    docker run --rm -v "$(pwd)/data:/app/data" -v "$(pwd)/artifacts:/app/artifacts" \
        spi-pipeline python -m src.pipeline config/helpdesk.yaml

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

Trained models can be saved and loaded using `save_model()`
and `load_model()` from `src.models`.

Each `.joblib` artifact contains:

- The fitted model.
- The training configuration.
- The fitted preprocessing steps, where applicable, including
  feature encoding, imputation and numerical scaling.

The loaded model accepts feature tables with the same schema
used during training, without refitting the preprocessing steps.

Only load model artifacts from trusted sources.