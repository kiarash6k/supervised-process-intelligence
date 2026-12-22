import pandas as pd
import pytest

from src.data_loading import CASE_ID, TIMESTAMP
from src.labels import compute_completion_times, compute_remaining_time
from src.prefixes import EVENTS, REMAINING_TIME, extract_prefixes


def test_completion_time_is_the_last_event_of_each_case(synthetic_log):
    """REQ-F08: one completion time per case, the timestamp of its last event."""
    completion_times = compute_completion_times(synthetic_log)

    assert set(completion_times.index) == set(synthetic_log[CASE_ID])
    for case_id, group in synthetic_log.groupby(CASE_ID):
        assert completion_times[case_id] == group[TIMESTAMP].iloc[-1]


def test_completion_time_does_not_depend_on_the_event_order(synthetic_log):
    reversed_log = synthetic_log.iloc[::-1]
    pd.testing.assert_series_equal(
        compute_completion_times(reversed_log), compute_completion_times(synthetic_log)
    )


@pytest.mark.parametrize("unit, expected", [("hours", 36.0), ("days", 1.5)])
def test_remaining_time_in_the_configured_unit(unit, expected):
    """REQ-F09 and REQ-F10: completion time minus last event, in hours or days."""
    completion = pd.Timestamp("2026-01-03 12:00")
    last_event = pd.Timestamp("2026-01-02 00:00")
    assert compute_remaining_time(completion, last_event, time_unit=unit) == expected


def test_remaining_time_is_zero_at_completion_and_rejects_other_units():
    completion = pd.Timestamp("2026-01-03 12:00")
    assert compute_remaining_time(completion, completion) == 0
    with pytest.raises(ValueError, match="time_unit"):
        compute_remaining_time(completion, completion, time_unit="minutes")


def test_prefixes_use_these_labels(synthetic_log):
    """The remaining time of every prefix is never negative and matches the definition."""
    completion_times = compute_completion_times(synthetic_log)
    for _, prefix in extract_prefixes(synthetic_log).iterrows():
        last_event = prefix[EVENTS][-1][TIMESTAMP]
        expected = compute_remaining_time(completion_times[prefix[CASE_ID]], last_event)
        assert prefix[REMAINING_TIME] == expected >= 0
