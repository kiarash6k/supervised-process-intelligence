"""
Remaining time prediction for running cases of an event log.

Every module has one responsibility. They are listed in the order in which the data passes through them:

- `src.data_loading`: read an event log and bring it into one standard form
- `src.explore`: descriptive statistics of a log
- `src.labels`: completion time of a case and remaining time of a prefix
- `src.prefixes`: one row per incomplete prefix of every case
- `src.split`: training, validation and test sets by case start time
- `src.features`: features of a prefix, encoding and scaling
- `src.models`: baselines, Ridge and Random Forest, saving and loading
- `src.tuning`: hyperparameter search on the validation set
- `src.evaluate`: errors, tables and plots
- `src.explain`: coefficients of the Ridge model
- `src.sensitivity`: compare Random Forest validation errors across training seeds
- `src.pipeline`: runs all steps from the raw log to the results
- `src.predict_remaining_time`: prototype that predicts with a saved model
- `src.seed` and `src.time_units`: random seed and time unit, shared by the other modules
"""
