from flight_delay.columns import SCHEDULE_COLUMNS, TARGET


def test_schedule_excludes_flight_outcomes():
    outcomes = {
        TARGET,
        "ArrTime",
        "DepTime",
        "DepDelay",
        "DepDel15",
        "ArrDelay",
        "ActualElapsedTime",
        "WeatherDelay",
        "Cancelled",
        "Diverted",
    }
    assert outcomes.isdisjoint(SCHEDULE_COLUMNS)


def test_schedule_has_unique_columns_and_date_for_temporal_split():
    assert "FlightDate" in SCHEDULE_COLUMNS
    assert len(SCHEDULE_COLUMNS) == len(set(SCHEDULE_COLUMNS))
