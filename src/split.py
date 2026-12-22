"""Chronological train, validation and test sets for case prefixes."""

import json
from math import floor, isclose, isfinite
from pathlib import Path

import pandas as pd

from src.data_loading import CASE_ID, TIMESTAMP


def split_prefixes(event_log: pd.DataFrame, prefixes: pd.DataFrame, *, train: float = 0.70, validation: float = 0.15, test: float = 0.15) -> tuple[dict[str, pd.DataFrame], dict]:
    """
    Assign whole cases by start time, then select their existing prefix rows.

    Args:
        event_log (pd.DataFrame): Normalized log with a case identifier and timestamp per event.
        prefixes (pd.DataFrame): Output of extract_prefixes for this log.
        train (float): Share of the cases for training. The three shares are positive and sum to one.
        validation (float): Share of the cases for validation.
        test (float): Share of the cases for the test set.

    Returns:
        tuple: The prefix tables and a JSON-compatible report, both keyed by partition name.
            Each table retains the input prefix order and index. Cases with equal start
            times retain their order of first appearance in the event log. Each partition
            receives at least one case. Cases ending after the start of the next partition
            are excluded to avoid temporal overlap, so the final partition sizes may differ
            from the requested shares.

    Raises:
        ValueError: For invalid shares, missing identifiers or times, fewer than three
            cases, prefix identifiers absent from the log, or an empty partition after
            temporal filtering.
    """
    shares = (train, validation, test)
    if not all(isfinite(s) and s > 0 for s in shares) or not isclose(sum(shares), 1):
        raise ValueError("Split shares must be positive and sum to one.")
    if event_log[[CASE_ID, TIMESTAMP]].isna().any().any():
        raise ValueError("Case identifiers and timestamps must be present.")

    # Stable sorting ensures that the order in which the events are passed to the function is remained
    cases = (event_log.groupby(CASE_ID, as_index=False, sort=False)
             .agg(start=(TIMESTAMP, "min"), end=(TIMESTAMP,"max"))
             .sort_values("start", kind="stable"))
    n = len(cases)
    if n < 3:
        raise ValueError("At least three cases are required.")
    
    # extract_prefixes returns a columnless table if all cases have one event.
    if prefixes.empty and CASE_ID not in prefixes:
        prefixes = prefixes.assign(**{CASE_ID: pd.Series(dtype=event_log[CASE_ID].dtype)})
    if not prefixes[CASE_ID].isin(cases[CASE_ID]).all():
        raise ValueError("A prefix refers to a case absent from the event log.")

    # Round by largest deficit while reserving one case for each partition.
    quotas = [n * share for share in shares] # 1. Calculate the number of cases in each group
    sizes = [max(1, floor(quota)) for quota in quotas] # 2. Rounding the values 

    # 3. If the sizes are too big, decrease them
    while sum(sizes) > n:
        # Choosing the biggest group as a donor
        donor = sizes.index(max(sizes))
        sizes[donor] -= 1
    # Give it to the group with the highest deficit 
    while sum(sizes) < n:
        receiver = max(range(3), key=lambda i: quotas[i] - sizes[i])
        sizes[receiver] += 1

    val_idx, val_size, _ = sizes
    test_idx = val_idx + val_size

    val_start = cases.iloc[val_idx]["start"]
    test_start = cases.iloc[test_idx]["start"]

    groups = {
        "train": cases.iloc[:val_idx],
        "validation": cases.iloc[val_idx:test_idx],
        "test": cases.iloc[test_idx:]
    }

    boundaries = {
        "train": val_start,
        "validation": test_start
    }
    
    partitions = {}
    report = {}
    for name, group in groups.items():
        og_size = len(group)

        if name in boundaries:
            group = group.loc[group["end"] <= boundaries[name]]

        if group.empty:
            raise ValueError(
                f"No cases remain in {name} after temporal filtering."
            )
        
        new_size = len(group)
        removed = og_size - new_size

        ids = group[CASE_ID].tolist()
        rows = prefixes.loc[prefixes[CASE_ID].isin(ids)].copy()
        partitions[name] = rows

        report[name] = {
            "case_ids": ids,
            "start_min": group["start"].iloc[0].isoformat(),
            "start_max": group["start"].iloc[-1].isoformat(),
            "end_max": group["end"].max().isoformat(),
            "case_count": new_size,
            "prefix_count": len(rows),
            "removed_count": removed,
        }

    return partitions, report


def save_split_report(report: dict, path: str | Path) -> None:
    """
    Save the split report as JSON, creating its folder if needed (REQ-F16).

    Args:
        report (dict): The report returned by split_prefixes, with the case identifiers,
            the start-time boundaries and the numbers of cases, prefixes and
            removed cases of each set.
        path (str or Path): The JSON file to write.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
