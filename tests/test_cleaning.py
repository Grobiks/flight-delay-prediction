import sqlite3
from pathlib import Path
from runpy import run_path

import pytest

cleaning = run_path(str(Path(__file__).parents[1] / "notebooks/cleaning/clean_bts.py"))


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({}, "kept"),
        ({"Cancelled": 1, "Diverted": 1, "ArrDel15": None}, "cancelled"),
        ({"Diverted": 1, "ArrDel15": None}, "diverted"),
        ({"Cancelled": None}, "unknown_status"),
        ({"ArrDel15": None, "CRSElapsedTime": None}, "missing_label"),
        ({"date_ok": False}, "invalid_date"),
        ({"time_ok": False}, "invalid_time"),
        ({"CRSElapsedTime": None}, "invalid_duration"),
        ({"Distance": 0}, "invalid_route"),
    ],
)
def test_first_matching_filter(changes, reason):
    row = {
        "Cancelled": 0,
        "Diverted": 0,
        "ArrDel15": 0,
        "FlightDate": "2023-01-02",
        "date_ok": True,
        "time_ok": True,
        "CRSElapsedTime": 100,
        "OriginAirportID": 1,
        "DestAirportID": 2,
        "Distance": 100,
        "Reporting_Airline": "9E",
        **changes,
    }
    fields = ", ".join(f":{key} AS {key}" for key in row)
    query = f"SELECT {cleaning['reason_sql']()} FROM (SELECT {fields})"
    db = sqlite3.connect(":memory:")
    try:
        assert db.execute(query, row).fetchone() == (reason,)
    finally:
        db.close()


def test_daily_sample_balance():
    counts = {"cancelled": 796, "diverted": 179, "kept": 17100}
    steps = cleaning["waterfall"](counts, 18075)
    assert steps[0]["remaining"] == 17279
    assert steps[-1]["remaining"] == 17100
    with pytest.raises(ValueError):
        cleaning["waterfall"](counts, 18076)
