"""
Prefixes
"""
import pandas as pd

from src.time_units import seconds_per_unit

from src.data_loading import CASE_ID, TIMESTAMP
REMAINING_TIME = "remaining_time"
EVENTS = "events" # THERE is no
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
        data (pd.DataFrame): The input data from which to extract prefixes. 
        time_unit: Unit for remaining time (hours or days).
        min_length: Minimum number of observed events required to generate a prefix. Defaults to 1.

    Returns:
        pd.DataFrame: A DataFrame with case ID, event list, and remaining time.
        Each row contains a prefix (partial sequence of events) for a case.

    Raises:
        ValueError: If min_length or time_unit is invalid.
    """
    if type(min_length) is not int or min_length < 1:
        raise ValueError("min_length must be a positive integer.")

    divisor = seconds_per_unit(time_unit)
    rows = []
    for case_id, group in data.groupby(CASE_ID):
        group = group.sort_values(by=TIMESTAMP, kind="stable")
        completion = group[TIMESTAMP].iloc[-1]
        for i in range(min_length, len(group)):
            observed = group.iloc[:i]
            remaining = completion - observed[TIMESTAMP].iloc[-1]
            rows.append({
                CASE_ID: case_id,
                EVENTS: observed.drop(columns=[CASE_ID]).to_dict(orient="records"),
                REMAINING_TIME: remaining.total_seconds() / divisor,
                PREFIX_LENGTH: i,
            })
    return pd.DataFrame(rows)
