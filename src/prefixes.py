"""Prefixes: one row per incomplete prefix of every case, with its remaining time."""

import pandas as pd

from src.data_loading import CASE_ID, TIMESTAMP
from src.labels import compute_completion_times, compute_remaining_time
from src.time_units import seconds_per_unit

REMAINING_TIME = "remaining_time"
EVENTS = "events"
PREFIX_LENGTH = "prefix_length"


def extract_prefixes(data: pd.DataFrame, *, min_length: int = 1, time_unit: str = "hours") -> pd.DataFrame:
    """
    Extract incomplete prefixes from each case.

    For a case with n events, prefixes of lengths min_length
    to n - 1 are generated. By default, all non-empty,
    incomplete prefixes are retained.

    The complete case is always excluded. Cases with at most
    min_length events produce no prefixes.

    Args:
        data (pd.DataFrame): A normalized event log (see load_dataset).
        min_length (int): Minimum number of observed events of a prefix. Defaults to 1.
        time_unit (str): Unit of the remaining time, "hours" (default) or "days".

    Returns:
        pd.DataFrame: One row per prefix with the case identifier, the list of its
            events, the remaining time and the prefix length.

    Raises:
        ValueError: If min_length or time_unit is invalid.
    """
    if type(min_length) is not int or min_length < 1:
        raise ValueError("min_length must be a positive integer.")

    seconds_per_unit(time_unit)  # reject an invalid unit also for an empty log
    completion_times = compute_completion_times(data)
    rows = []
    for case_id, group in data.groupby(CASE_ID):
        group = group.sort_values(by=TIMESTAMP, kind="stable")
        completion = completion_times[case_id]
        for i in range(min_length, len(group)):
            observed = group.iloc[:i]
            last_event = observed[TIMESTAMP].iloc[-1]
            rows.append({
                CASE_ID: case_id,
                EVENTS: observed.drop(columns=[CASE_ID]).to_dict(orient="records"),
                REMAINING_TIME: compute_remaining_time(completion, last_event, time_unit=time_unit),
                PREFIX_LENGTH: i,
            })
    return pd.DataFrame(rows)
