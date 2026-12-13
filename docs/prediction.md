# Predicting with a saved model

The script `src/predict_remaining_time.py` predicts the remaining time of running cases (REQ-F40).

## Using precompiled models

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
