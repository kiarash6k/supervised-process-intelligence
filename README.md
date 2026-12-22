# supervised-process-intelligence

Predicts the remaining time of running cases from event logs (Supervised Process Intelligence lab).
The pipeline compares two baselines, Ridge regression and a Random Forest on the Helpdesk and the
Rabobank log.

## Quick start

From a fresh clone to a first prediction, using the Helpdesk log that is already in the repository.
You need Git and Python 3.12 on macOS or Linux. To run everything in a container, see [Docker](#docker).

1. **Install** the project in a virtual environment:

   ```bash
   git clone https://github.com/kiarash6k/supervised-process-intelligence.git
   cd supervised-process-intelligence
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Check the data.** This prints the statistics of the log, starting with 4,580 cases and 21,348 events:

   ```bash
   python -m src.explore config/helpdesk.yaml
   ```

3. **Run the pipeline.** It trains and evaluates the four models in less than a minute:

   ```bash
   python -m src.pipeline config/helpdesk.yaml
   ```

4. **Predict** the remaining time of one running case with the saved Random Forest:

   ```bash
   python -m src.predict_remaining_time artifacts/models/helpdesk/random_forest.joblib tests/data/test_helpdesk_case.json artifacts
   cat artifacts/predictions.csv
   ```

5. **Find the output** in the folder `artifacts/`:

   | File | Content |
   |---|---|
   | `predictions.csv` | the prediction of step 4, in hours |
   | `results_helpdesk.csv` | MAE and RMSE of every model on the validation and test sets |
   | `errors_by_length_helpdesk.csv` and `.png` | test errors for prefixes of 2, 5 and 10 events |
   | `actual_vs_predicted_helpdesk.png` | actual against predicted remaining time |
   | `models/helpdesk/` | the trained models |

Next steps: the Rabobank log, tuning and all output files ([pipeline](docs/pipeline.md)), what the
results mean ([results](docs/results.md)) and predictions for your own cases ([prediction](docs/prediction.md)).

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
resource. The pipeline takes about 4 minutes and 2 GB of memory on a laptop (see [Runtime](docs/results.md#runtime)).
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

    python -m src.pipeline config/helpdesk.yaml
    python -m src.pipeline config/rabobank.yaml

It prints MAE and RMSE for the validation and test sets and writes the results, predictions, plots and
trained models to `artifacts/` (change the folder with `--output`). Add `--tune` to repeat the
hyperparameter search.

### Predict with a saved model

Run the pipeline first, then:

    python -m src.predict_remaining_time artifacts/models/helpdesk/random_forest.joblib tests/data/test_helpdesk_case.json artifacts

## Documentation

- [Pipeline](docs/pipeline.md): steps, output files, prefixes, time units, seed, hyperparameter search and saved models
- [Results](docs/results.md): errors per model, runtime, mean values per activity and test set isolation
- [Prediction](docs/prediction.md): CSV and JSON input for the prediction script
- [API documentation](https://kiarash6k.github.io/supervised-process-intelligence/), generated with pdoc

The comparison of training and validation errors, the influence of
hyperparameters and the analysis of potential overfitting and
underfitting are documented in
[Overfitting and underfitting analysis](docs/results.md#overfitting-and-underfitting-analysis).

## Docker

The commands are the same on macOS and Linux. Build the image:

```bash
docker build -t spi-pipeline .
```

The raw logs are not part of the image, so mount `data/` into the container. Run the tests inside it:

```bash
docker run --rm -v "$(pwd)/data:/app/data" spi-pipeline
```

Run the pipeline. The second mount keeps the output files on your computer, and `--user` makes them
belong to you instead of root:

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$(pwd)/data:/app/data" -v "$(pwd)/artifacts:/app/artifacts" \
    spi-pipeline python -m src.pipeline config/helpdesk.yaml
```
    docker run --rm -v "$(pwd)/data:/app/data" -v "$(pwd)/artifacts:/app/artifacts" \
        spi-pipeline python -m src.pipeline config/helpdesk.yaml

## Seed sensitivity

To evaluate the sensitivity of Random Forest to different random
seeds, run the following command after generating the feature
tables for both datasets:

    python -m src.sensitivity

The experimental setup, results and comparison of model rankings
are documented in [Sensitivity to random seeds](docs/results.md#sensitivity-to-random-seeds).

Every other `python -m src...` command runs the same way: write it after `spi-pipeline`.
