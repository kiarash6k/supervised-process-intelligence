# Pipeline

What the pipeline does and which files it writes. Commands are run from the repository root; see the
[README](../README.md) for the setup.

## Run the pipeline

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
- `mean_per_activity_<name>.csv` and `mean_per_activity_train_<name>.csv`: the mean remaining time per last
  activity, over all prefixes and over the training prefixes only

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

## Docker on macOS and Linux

The Docker commands of the [README](../README.md#docker) and a prediction were run without changes on a fresh clone
on 22 December 2026 (REQ-N14):

| System | Docker Engine | Build | Tests | Pipeline | Prediction |
|---|---|---|---|---|---|
| macOS 27.0 (Apple silicon), Docker Desktop | 29.9.3 | passed | passed | passed | passed |
| Linux 7.0 (arm64), user without root rights | 29.10.2 | passed | passed | passed | passed |

Both systems gave the same errors and the same prediction. The `docker` workflow repeats the commands
on Ubuntu for every push and pull request. Without `--user`, the output files on Linux belong to root and
can only be changed or deleted with root rights.

## Prefix generation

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

## Time units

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

## Random seed

All randomness uses the seed in `config/pipeline.yaml` (`seed: 42`). Read it with
`src.seed.load_seed()` and apply it with `src.seed.set_seed(seed)` at the start of a run.

## Hyperparameter search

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

The output directory contains `tuning_results_<name>.csv` with training
and validation MAE and RMSE per candidate and `best_params_<name>.json` with the selected
parameters. To use a new selection, copy the contents of `best_params` into
`hyperparameters` in the dataset YAML and rerun without `--tune`.
The CLI leaves the YAML files unchanged.

Please put the found hyperparameters into the corresponding configuration file to evaluate the models.

## Model Persistence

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
