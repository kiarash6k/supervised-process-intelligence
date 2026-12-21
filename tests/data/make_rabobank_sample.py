"""
Generate tests/data/rabobank_sample.csv, a small made-up log in the file format of
the Rabobank incident activity log (BPI Challenge 2014).

The file has the column names, the ";" separator and the "%d-%m-%Y %H:%M:%S"
timestamps of Detail_Incident_Activity.csv, so the real configuration
config/rabobank.yaml can read it. The cases are invented: 40 incidents that start
every two days from 1 March 2013, with four to nine events each, the activity names
and team names of the real log, and a duration of one to six days. The events of
some cases are written out of time order on purpose, like in the real file.

Run it from the repository root (the result is committed, so this is only needed
to change the sample):

    python tests/data/make_rabobank_sample.py
"""

import random
from datetime import datetime, timedelta
from pathlib import Path

OUTPUT = Path(__file__).with_name("rabobank_sample.csv")
HEADER = (
    "Incident ID;DateStamp;IncidentActivity_Number;IncidentActivity_Type;"
    "Assignment Group;KM number;Interaction ID"
)
MIDDLE_ACTIVITIES = [
    "Assignment",
    "Reassignment",
    "Operator Update",
    "Update from customer",
    "Mail to Customer",
    "Caused By CI",
    "Analysis/Research",
    "Callback Request",
]
TEAMS = [f"TEAM{number:04d}" for number in range(1, 9)]
CASES = 40


def make_rows() -> list[str]:
    rng = random.Random(113)
    first_start = datetime(2013, 3, 1, 8, 0, 0)
    rows = []
    event_number = 1
    for case in range(CASES):
        start = first_start + timedelta(days=2 * case, minutes=rng.randint(0, 240))
        duration = timedelta(hours=rng.randint(24, 144))
        middle = rng.randint(2, 7)
        offsets = sorted(rng.random() for _ in range(middle))
        events = [("Open", start)]
        events += [
            (rng.choice(MIDDLE_ACTIVITIES), start + duration * offset)
            for offset in offsets
        ]
        events += [("Resolved", start + duration), ("Closed", start + duration)]
        case_rows = []
        for activity, moment in events:
            case_rows.append(
                ";".join(
                    [
                        f"IM{case + 1:07d}",
                        moment.strftime("%d-%m-%Y %H:%M:%S"),
                        f"001A{event_number:07d}",
                        activity,
                        rng.choice(TEAMS),
                        f"KM{rng.randint(1, 30):07d}",
                        f"SD{case + 1:07d}",
                    ]
                )
            )
            event_number += 1
        if case % 5 == 0:
            case_rows.reverse()
        rows.extend(case_rows)
    return rows


if __name__ == "__main__":
    OUTPUT.write_text("\n".join([HEADER, *make_rows()]) + "\n", encoding="utf-8")
