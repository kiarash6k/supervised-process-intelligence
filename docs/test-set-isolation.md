# Test set isolation (REQ-N13)

The dataset configuration specifies the input attributes and the pipeline
defines the model families before evaluation. The raw log is split by case
and start time. During tuning, only training and validation feature tables
are generated and read. Each candidate fits preprocessing and regression
on training prefixes. Validation MAE selects the hyperparameters for each
model under the default configuration.

The selected models are refitted on training prefixes only. The separate
evaluation command reports validation and test MAE and RMSE for the
configured models. Test scores are reserved for reporting and must not
guide changes to features, model families or hyperparameters.

In `tests/test_pipeline.py`, `test_tune_on_validation_only` checks the
tables read, rejects final evaluation during tuning and repeats the search
with an invalid test table to check that the scores and selection agree.
