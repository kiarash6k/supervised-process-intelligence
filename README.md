# supervised-process-intelligence

Predicts the remaining time of running cases from event logs (Supervised Process Intelligence lab).
The pipeline compares two baselines, Ridge regression and a Random Forest on the Helpdesk and the Rabobank log.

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

## Datasets

The raw logs belong in `data/`. The code never changes them.

**Helpdesk** (`data/help-desk-log.csv`, included in the repository): "Dataset belonging to the help desk log of an
Italian Company", M. Polato, 4TU.ResearchData, 2017, DOI [10.4121/uuid:0c60edf1-6f83-4e75-9367-4c63b3e9d5bb](https://doi.org/10.4121/uuid:0c60edf1-6f83-4e75-9367-4c63b3e9d5bb),
original file name `finale.csv`. 4,580 cases, 21,348 events, 14 activities. MD5: `a91d74377c55be5cbdfda05dae69db30`.

**Rabobank** (`data/Detail_Incident_Activity.csv`, not included, 39 MB): "BPI Challenge 2014: Activity log for
incidents", B. van Dongen, 4TU.ResearchData, 2014, DOI [10.4121/uuid:86977bac-f874-49cf-8337-80f26bf5d2ef](https://doi.org/10.4121/uuid:86977bac-f874-49cf-8337-80f26bf5d2ef).
46,616 cases, 466,737 events, 39 activities. MD5: `afecd95a464271b97c745f361d3516af`. Download
`Detail_Incident_Activity.csv` from the DOI page and put it into `data/` without changing it. The log has no resource
column, so the team ("Assignment Group") is used as the resource.

Another log needs only a new file in `config/`, see [How to extend it](ARCHITECTURE.md#how-to-extend-it).

## Setup

Python 3.12 and the exact package versions of `requirements.txt`, installed as in step 1 of the
[quick start](#quick-start), or [Docker](#docker). Run all commands from the repository root.

## Reproduction

From the raw log to the tables and plots in `artifacts/`. The seed and the selected hyperparameters are in
`config/`, so a repeated run on the same computer gives the same errors.

```bash
python -m src.explore config/helpdesk.yaml
python -m src.pipeline config/helpdesk.yaml
```

For the Rabobank log (download it first; the pipeline takes about 4 minutes and 2 GB of memory on a laptop):

```bash
python -m src.explore config/rabobank.yaml
python -m src.pipeline config/rabobank.yaml
```

- `--tune` repeats the hyperparameter search on the validation set, `--output <folder>` changes the output folder.
- `python -m src.explain` saves the Ridge coefficients of both logs, after both pipelines have run.

## Prototype

Predict the remaining time of every case in a CSV log, or of one case in a JSON file, with a saved model:

```bash
python -m src.predict_remaining_time artifacts/models/helpdesk/random_forest.joblib tests/data/test_multiple_helpdesk_cases.csv artifacts
```

The result is `artifacts/predictions.csv`. The input formats are in the [prediction guide](docs/prediction.md).

## Tests

```bash
python -m pytest
python -m pytest --cov=src --cov-report=term-missing
ruff check .
```

The second command shows the line coverage; `labels.py`, `prefixes.py`, `split.py` and `features.py` need at least
80%. Ruff checks the style and the docstrings. GitHub runs the tests and Ruff for every pull request.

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

Every other `python -m src...` command runs the same way: write it after `spi-pipeline`.

## Additional checks

The scripts in `checks/` produce further numbers of the [results](docs/results.md):

```bash
python -m checks.bootstrap_rmse
python -m checks.median_baselines
python -m checks.measure_stages config/helpdesk.yaml 3
```

The first needs only the committed files in `artifacts/`, the second both logs and the third the log of the
given configuration. The last argument of the third is the number of repetitions.

## Seed sensitivity

After generating feature tables for both datasets, run `python -m src.sensitivity` to reproduce the [seed sensitivity analysis](docs/results.md#sensitivity-to-random-seeds).

## Documentation

- [Architecture](ARCHITECTURE.md): modules, data flow and design decisions
- [Pipeline](docs/pipeline.md): steps, settings, output files and hyperparameter search
- [Results](docs/results.md): errors per model, runtime and interpretation
- [Overfitting and underfitting analysis](docs/results.md#overfitting-and-underfitting-analysis)
- [Prediction](docs/prediction.md): input formats of the prediction script
- [API documentation](https://kiarash6k.github.io/supervised-process-intelligence/): every function, generated with
  pdoc (locally: `python -m pdoc -d google src`)
