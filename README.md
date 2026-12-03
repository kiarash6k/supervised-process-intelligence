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


## Usage

Run all commands from the repository root with the dependencies installed.

Run the tests (some of them read `data/help-desk-log.csv`):

    python -m pytest

Compute the descriptive statistics of a log (case, event, activity and variant counts
and the case duration). The result is printed and saved to `artifacts/statistics_<name>.json`:

    python -m src.explore config/helpdesk.yaml

### Run the pipeline

From the raw log to the errors of the mean baseline and the Ridge model:

    python -m src.pipeline config/helpdesk.yaml

It builds the prefixes with their remaining time in the chosen units (hours by default or days), splits the cases by start time,
fits both models on the training cases and prints MAE and RMSE for the validation and test
sets. It writes these files to `artifacts/` (change the folder with `--output`):

- `results_<name>.csv`: the errors per model and set
- `predictions_<name>.csv`: the true and predicted remaining time of every prefix
- `split_<name>.json`: which case is in which set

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
