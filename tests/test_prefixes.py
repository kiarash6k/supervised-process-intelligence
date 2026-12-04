import pytest

from src.data_loading import CASE_ID
from src.prefixes import PREFIX_LENGTH, REMAINING_TIME, extract_prefixes


def test_default_prefix_lengths(synthetic_log):
    """Test that the default prefix length is working"""
    prefixes = extract_prefixes(synthetic_log)

    for case_id, group in synthetic_log.groupby(CASE_ID):
        case_prefixes = prefixes.loc[
            prefixes[CASE_ID] == case_id
        ]

        expected = list(range(1, len(group)))

        assert case_prefixes[PREFIX_LENGTH].tolist() == expected

def test_extract_prefixes_returns_dataframe(synthetic_log):
    """Test that extract_prefixes returns a DataFrame with the correct structure."""
    prefixes = extract_prefixes(synthetic_log)
    
    assert isinstance(prefixes, type(synthetic_log))
    assert "case:concept:name" in prefixes.columns
    assert "events" in prefixes.columns
    assert "remaining_time" in prefixes.columns
    assert len(prefixes) > 0


def test_extract_prefixes_events_are_lists(synthetic_log):
    """Test that each event column contains a list of event dictionaries."""
    prefixes = extract_prefixes(synthetic_log)
    
    for idx in range(len(prefixes)):
        events = prefixes.iloc[idx]["events"]
        assert isinstance(events, list)
        assert len(events) > 0
        for event in events:
            assert isinstance(event, dict)


def test_extract_prefixes_remaining_time_is_numeric(synthetic_log):
    """Test that remaining_time is numeric (float or int)."""
    prefixes = extract_prefixes(synthetic_log)
    
    for idx in range(len(prefixes)):
        remaining_time = prefixes.iloc[idx][REMAINING_TIME]
        assert isinstance(remaining_time, (int, float)), f"Row {idx}: remaining_time should be numeric"
        assert remaining_time >= 0, f"Row {idx}: remaining_time should be non-negative"


def test_extract_prefixes_number_of_rows(synthetic_log):
    """Test that the number of prefix rows matches expectations."""
    prefixes = extract_prefixes(synthetic_log)
    
    # For synthetic_log: 4 cases with 3, 3, 4, 3 events respectively
    # Number of prefixes = (3-1) + (3-1) + (4-1) + (3-1) = 2 + 2 + 3 + 2 = 9
    expected_rows = sum(len(group) - 1 for _, group in synthetic_log.groupby("case:concept:name"))
    assert len(prefixes) == expected_rows

@pytest.mark.parametrize("min_length, expected_count",[(2, 5), (3, 1), (4, 0),(5, 0)])
def test_custom_min_prefix_length(synthetic_log, min_length, expected_count):
    prefixes = extract_prefixes(synthetic_log, min_length=min_length)

    assert len(prefixes) == expected_count

    if not prefixes.empty:
        assert (prefixes[PREFIX_LENGTH] >= min_length).all()

        for case_id, group in prefixes.groupby(CASE_ID):
            case_length = (synthetic_log[CASE_ID] == case_id).sum()

            assert group[PREFIX_LENGTH].tolist() == list(range(min_length, case_length))

@pytest.mark.parametrize("min_length",[0, -1, 1.5, "2", None, True])
def test_invalid_min_prefix_length(synthetic_log, min_length):
    with pytest.raises(ValueError, match="positive integer"):
        extract_prefixes(synthetic_log, min_length=min_length)