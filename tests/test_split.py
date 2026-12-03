import json

import pandas as pd
import pytest

from src.data_loading import CASE_ID, TIMESTAMP
from src.prefixes import extract_prefixes
from src.split import save_split_report, split_prefixes


def test_chronology_case_integrity_and_saved_report(synthetic_log, tmp_path):
    prefixes = extract_prefixes(synthetic_log)
    parts, report = split_prefixes(synthetic_log, prefixes)
    expected = {"train": ["c1", "c2"], "validation": ["c3"], "test": ["c4"]}

    for name, ids in expected.items():
        assert report[name]["case_ids"] == ids

        rows = prefixes.loc[prefixes[CASE_ID].isin(ids)]
        pd.testing.assert_frame_equal(parts[name], rows)
        assert report[name]["case_count"] == len(ids)
        assert report[name]["prefix_count"] == len(rows)

        starts = synthetic_log[synthetic_log[CASE_ID].isin(ids)].groupby(CASE_ID)[TIMESTAMP].min()
        assert report[name]["start_min"] == starts.min().isoformat()
        assert report[name]["start_max"] == starts.max().isoformat()

        events = synthetic_log.loc[synthetic_log[CASE_ID].isin(ids)]
        assert report[name]["end_max"] == events[TIMESTAMP].max().isoformat()
        assert report[name]["removed_count"] == 0

        assert sum(
            group["case_count"] + group["removed_count"]
            for group in report.values()
            ) == synthetic_log[CASE_ID].nunique()

    path = tmp_path / "artifacts" / "split.json"
    save_split_report(report, path)
    assert json.loads(path.read_text()) == report


def test_default_and_custom_shares_with_equal_starts():
    log = pd.DataFrame({
        CASE_ID: range(20),
        TIMESTAMP: pd.Timestamp("2026-01-01"),
    })

    empty = extract_prefixes(log)
    shuffled = log.sample(frac=1, random_state=7)

    _, default = split_prefixes(shuffled, empty)

    ids = shuffled[CASE_ID].tolist()

    assert default["train"]["case_ids"] == ids[:14]
    assert default["validation"]["case_ids"] == ids[14:17]
    assert default["test"]["case_ids"] == ids[17:]

    assert all(
        group["prefix_count"] == 0
        for group in default.values()
    )

    _, custom = split_prefixes(shuffled, empty, train=0.5, validation=0.25, test=0.25)

    assert [group["case_count"] for group in custom.values()] == [10, 5, 5]


def test_overlapping_case_is_excluded(synthetic_log):
    log = synthetic_log.copy()
    first = log[CASE_ID] == "c1"

    log.loc[log[first][TIMESTAMP].idxmax(), TIMESTAMP] = pd.Timestamp("2021-01-01")

    parts, report = split_prefixes(log, extract_prefixes(log))

    for name in ("train", "validation", "test"):
        assert "c1" not in report[name]["case_ids"]
        assert not (parts[name][CASE_ID] == "c1").any()

def test_no_temporal_overlap(synthetic_log):
    log = synthetic_log

    _, report = split_prefixes(log, extract_prefixes(log))

    def get_events(name):
        ids = report[name]["case_ids"]
        return log.loc[log[CASE_ID].isin(ids)]

    train = get_events("train")
    validation = get_events("validation")
    test = get_events("test")

    assert train[TIMESTAMP].max()<= validation[TIMESTAMP].min()

    assert validation[TIMESTAMP].max() <= test[TIMESTAMP].min()


@pytest.mark.parametrize("shares", [(0, .5, .5), (.8, .2, .2), (float("nan"), .5, .5)])
def test_invalid_shares(synthetic_log, shares):
    with pytest.raises(ValueError, match="shares"):
        split_prefixes(synthetic_log, pd.DataFrame(), train=shares[0], validation=shares[1], test=shares[2])


def test_too_few_cases(synthetic_log):
    log = synthetic_log[synthetic_log[CASE_ID].isin(["c1", "c2"])]
    with pytest.raises(ValueError, match="three cases"):
        split_prefixes(log, extract_prefixes(log))


def test_unknown_prefix_case(synthetic_log):
    with pytest.raises(ValueError, match="absent"):
        split_prefixes(synthetic_log, pd.DataFrame({CASE_ID: ["unknown"]}))

def test_overlapping_cases_at_both_boundaries():
    log = pd.DataFrame({
        CASE_ID: [
            "a", "a",
            "b", "b",
            "c", "c",
            "d", "d",
            "e", "e",
            "f", "f",
        ],
        TIMESTAMP: pd.to_datetime([
            "2026-01-01", "2026-01-02",
            "2026-01-03", "2026-01-08",
            "2026-01-04", "2026-01-05",
            "2026-01-06", "2026-01-07",
            "2026-01-08", "2026-01-12",
            "2026-01-10", "2026-01-15",
        ]),
    })

    prefixes = pd.DataFrame({
        CASE_ID: list("abcdef")
    })

    parts, report = split_prefixes(log, prefixes, train=0.5, validation=0.3, test=0.2)

    assert report["train"]["case_ids"] == ["a", "c"]
    assert report["validation"]["case_ids"] == ["d"]
    assert report["test"]["case_ids"] == ["f"]

    assert report["train"]["removed_count"] == 1
    assert report["validation"]["removed_count"] == 1
    assert report["test"]["removed_count"] == 0

    assert parts["train"][CASE_ID].tolist() == ["a", "c"]
    assert parts["validation"][CASE_ID].tolist() == ["d"]

def test_empty_partition_after_filtering(synthetic_log):
    log = synthetic_log.copy()

    for case_id in ["c1", "c2"]:
        mask = log[CASE_ID] == case_id
        last = log.loc[mask, TIMESTAMP].idxmax()
        log.loc[last, TIMESTAMP] = pd.Timestamp("2030-01-01")

    with pytest.raises(ValueError, match="No cases remain in train"):
        split_prefixes(log, extract_prefixes(log))

@pytest.mark.parametrize("column", [CASE_ID, TIMESTAMP])
def test_missing_case_id_or_timestamp(synthetic_log, column):
    log = synthetic_log.copy()
    log.loc[log.index[0], column] = None

    with pytest.raises(ValueError, match="must be present"):
        split_prefixes(log, pd.DataFrame())

def test_fractional_split_rounding():
    log = pd.DataFrame({
        CASE_ID: range(10),
        TIMESTAMP: pd.date_range("2026-01-01", periods=10),
    })

    _, report = split_prefixes(log, pd.DataFrame())

    assert report["train"]["case_count"] == 7
    assert report["validation"]["case_count"] == 2
    assert report["test"]["case_count"] == 1
