"""Labels: the completion time of each case and the remaining time of a prefix."""

import pandas as pd

from src.data_loading import CASE_ID, TIMESTAMP
from src.time_units import seconds_per_unit


def compute_completion_times(event_log: pd.DataFrame) -> pd.Series:
    """
    Compute the completion time of each case (REQ-F08).

    The completion time is the timestamp of the last event of the case.

    Args:
        event_log (pd.DataFrame): A normalized event log (see load_dataset).

    Returns:
        pd.Series: The completion times, indexed by case identifier.
    """
    return event_log.groupby(CASE_ID)[TIMESTAMP].max()


def compute_remaining_time(completion: pd.Timestamp, last_event: pd.Timestamp, *, time_unit: str = "hours") -> float:
    """
    Compute the remaining time of a prefix (REQ-F09).

    The remaining time is the completion time of the case minus the timestamp of
    the last event of the prefix. It is never negative, because no event of a case
    is later than its completion time.

    Args:
        completion (pd.Timestamp): The completion time of the case.
        last_event (pd.Timestamp): The timestamp of the last event of the prefix.
        time_unit (str): The unit of the result, "hours" (default) or "days".

    Returns:
        float: The remaining time in the given unit.

    Raises:
        ValueError: If the time unit is unsupported.
    """
    return (completion - last_event).total_seconds() / seconds_per_unit(time_unit)
