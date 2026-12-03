"""
Prefixes
"""
import pandas as pd

from src.data_loading import CASE_ID, TIMESTAMP
REMAINING_TIME = "remaining_time"
EVENTS = "events" # THERE is no
PREFIX_LENGTH = "prefix_length"
def extract_prefixes(data: pd.DataFrame, useDay=False, *, min_length: int = 1)-> pd.DataFrame:
    """
    Extract incomplete prefixes from each case.

    For a case with n events, prefixes of lengths min_length
    to n - 1 are generated. By default, all non-empty,
    incomplete prefixes are retained.

    The complete case is always excluded. Cases with at most
    min_length events produce no prefixes.

    Args:
        data (pd.DataFrame): The input data from which to extract prefixes. 
        min_length: Minimum number of observed events required to generate a prefix. Defaults to 1.

    Returns:
        pd.DataFrame: A DataFrame with case ID, event list, and remaining time.
        Each row contains a prefix (partial sequence of events) for a case.

    Raises:
        ValueError: If min_length is not a positive integer.
    """
    if type(min_length) is not int or min_length < 1:
        raise ValueError("min_length must be a positive integer.")

    prefixes = pd.DataFrame()
    for case_id, group in data.groupby(CASE_ID):
        group = group.sort_values(by=TIMESTAMP, kind="stable")
        for i in range(min_length, len(group)):
            group_cut = group.iloc[:i]
            processed_group_cut = group_cut.copy()
            processed_group_cut.drop(columns=[CASE_ID], inplace=True)
            group_as_dict = processed_group_cut.to_dict(orient='records')
            # very chuddy implementation
            prefix = {CASE_ID: [case_id], EVENTS: [group_as_dict],
                      REMAINING_TIME: [(group[TIMESTAMP].max() - group_cut[TIMESTAMP].max()).total_seconds() / 3600 if not useDay else (group[TIMESTAMP].max() - group_cut[TIMESTAMP].max()).total_seconds() / 86400], PREFIX_LENGTH: [len(group_cut)]}

            prefixes = pd.concat([prefixes, pd.DataFrame(prefix)], ignore_index=True)
    return prefixes
