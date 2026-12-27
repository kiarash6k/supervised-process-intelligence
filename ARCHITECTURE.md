# Architecture

How the code is organized, how the data flows through it, and why it is built this way. The commands are in
the [README](README.md); every function is described in the
[API documentation](https://kiarash6k.github.io/supervised-process-intelligence/).

## Overview

The project has two processes. The **training** turns a raw event log into trained models, error tables and plots.
The **prediction** loads one saved model and predicts the remaining time of running cases. They share only the
files in the folder `artifacts/`.

```mermaid
flowchart TB
    config[/"config/*.yaml"/] --> load
    subgraph training ["Training: python -m src.pipeline"]
        log[/"data/<br>raw log, CSV or XES"/] --> load["data_loading<br>read, check, standardize, sort"]
        load --> prefixes["labels + prefixes<br>one row per incomplete prefix"]
        prefixes --> split["split<br>train / validation / test by start time"]
        split --> features["features<br>raw features per prefix"]
        features --> models["models<br>fit on train only"]
        models --> evaluate["evaluate<br>MAE, RMSE, plots"]
        features -.->|"--tune: train + validation"| tuning["tuning<br>grid search"]
        tuning -.-> models
    end
    models --> store[("artifacts/")]
    evaluate --> store
    subgraph prediction ["Prediction: python -m src.predict_remaining_time"]
        running[/"running cases<br>CSV or JSON"/] --> predict["same loading and features<br>+ saved model"]
    end
    store --> predict
    predict --> result[/"predictions.csv"/]
```

## Modules

Each module in `src/` has one responsibility.

| Module | Responsibility | Main functions | Requirements |
|---|---|---|---|
| `data_loading.py` | Read a CSV or XES log, check it, rename the columns to the standard names, parse the timestamps, sort the events | `load_dataset`, `load_config` | REQ-F01 to F06 |
| `explore.py` | Descriptive statistics of a log | `compute_statistics` | REQ-F07 |
| `labels.py` | Completion time of a case, remaining time of a prefix | `compute_completion_times`, `compute_remaining_time` | REQ-F08 to F10 |
| `prefixes.py` | One row per incomplete prefix of every case | `extract_prefixes` | REQ-F11, F12 |
| `split.py` | Training, validation and test sets by case start time | `split_prefixes` | REQ-F13 to F16 |
| `features.py` | Raw features of a prefix; encoding, imputation and scaling | `build_feature_table`, `build_preprocessor` | REQ-F17 to F24 |
| `models.py` | Two baselines, Ridge and Random Forest; saving and loading | `build_*`, `save_model`, `load_model` | REQ-F25 to F28, F31 |
| `tuning.py` | Hyperparameter search on the validation set | `run_search` | REQ-F29, N13 |
| `evaluate.py` | Errors, comparison tables and plots | `compute_errors`, `save_evaluation`, `save_signed_errors` | REQ-F32 to F36 |
| `sensitivity.py` | Compare Random Forest validation errors across seeds with fixed data and hyperparameters | `run_sensitivity_analysis`, `summarize_sensitivity` | REQ-F39 |
| `explain.py` | Coefficients of the Ridge model | `feature_importance` | REQ-F38, N11 |
| `pipeline.py` | Runs all steps of the training | `run_pipeline`, `fit_and_save_models` | REQ-F30, N02 |
| `predict_remaining_time.py` | Prototype: predicts with a saved model, as a script or a Python function | `predict_remaining_time` | REQ-F40 to F42 |
| `seed.py`, `time_units.py` | Random seed and time unit, shared by the other modules | `set_seed`, `seconds_per_unit` | REQ-N01, F10 |

There are no circular imports. `pipeline.py` is the only module that knows all steps, and no other module imports it. The prototype uses `data_loading`, `features` and `models` directly, so a running case is prepared
by the same code as the training data.

## Data between the steps

1. **Event log**: one row per event with the columns `case:concept:name`, `concept:name`, `time:timestamp`,
   `org:resource` and the static attributes of the configuration. All other columns are dropped, for example
   "Variant", which describes the whole case including its future.
2. **Prefixes**: one row per prefix with the case, its list of events, the prefix length and the remaining time.
3. **Feature tables** `features_<name>_<set>.csv`: one row per prefix with raw features, not yet encoded.
4. **Saved model** `models/<configuration file>/<model>.joblib`: the fitted scikit-learn model with its fitted preprocessing, and
   the configuration it was trained with (column names, timestamp format, time unit, seed, hyperparameters).

All output files are listed in [docs/pipeline.md](docs/pipeline.md#run-the-pipeline).

## Design decisions

- **Configuration instead of code.** Each log has one file in `config/`. The seed, time unit, split shares and default
  hyperparameters are in `config/pipeline.yaml`. The Rabobank log needed no change to the code (REQ-F06, F28).
- **Split by time, with whole cases.** The oldest cases are used for training and the newest for testing. A case that is
  still running when the next set starts is removed, so no information from the future is used (REQ-F14, F15).
- **Raw features are saved, encoders are fitted later.** Encoders and scalers are part of the scikit-learn pipeline
  and are fitted on the training set only (REQ-F23).
- **Model and preprocessing in one file.** The prediction needs no other output of the training, and cannot
  use a different encoding (REQ-F31).
- **The test set is not available during tuning.** `--tune` creates only the training and validation feature tables. See the
  [note on test set isolation](docs/test-set-isolation.md) (REQ-N13).
- **Unknown values do not stop a prediction.** The encoder ignores categories that did not occur in the training, and the
  activity baseline uses the overall mean (REQ-F22, F41).

## How to extend it

- **A new log**: add a file in `config/` with the path, column names, timestamp format and static attributes.
- **A new feature**: add it in `extract_prefix_features` and to the column lists in `build_preprocessor`.
- **A new model**: add a `build_*` function in `models.py`, its hyperparameters in `config/pipeline.yaml` and an entry in
  `fit_and_save_models`; for the search also in `model_builders` of `tuning.py`.

## Folders and automatic checks

| Folder | Content |
|---|---|
| `src/` | the modules above |
| `config/` | one file per log and the shared settings |
| `data/` | raw logs, never changed by the code |
| `artifacts/` | everything the code writes |
| `tests/` | unit tests per module, workflow tests, a synthetic log and a small invented Rabobank sample |
| `checks/` | scripts for additional measurements (bootstrap, median baselines, time per stage), not part of the pipeline |
| `docs/` | pipeline, results and prediction in detail |

| GitHub workflow | Runs on | Checks |
|---|---|---|
| `tests` | every push and pull request | Ruff (style and docstrings) and all tests |
| `docker` | every push and pull request | builds the image, runs the tests, the Helpdesk pipeline and a prediction in it |
| `pr-description` | every pull request | the description says what changed |
| `website` | every push to `master` | builds the API documentation with pdoc and publishes it |
