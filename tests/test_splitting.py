import json
from datetime import date
from pathlib import Path

import pytest
from pyspark.sql import functions as F

from flight_delay.features import EXCLUDED_FROM_FEATURES, FEATURE_COLUMNS, transform_features
from flight_delay.splitting import calculate_split_statistics, split_by_time

ROOT = Path(__file__).parents[1]


@pytest.fixture
def fixture_rows():
    return json.loads((ROOT / "notebooks/checks/fixture/flights_sample.json").read_text())


def test_fixture_split_and_statistics(spark, fixture_rows):
    source = spark.createDataFrame(fixture_rows).withColumn("FlightDate", F.to_date("FlightDate"))
    parts = split_by_time(source)
    train, validation, test = parts.train, parts.validation, parts.test
    assert (train.count(), validation.count(), test.count()) == (3, 2, 3)
    assert train.count() + validation.count() + test.count() == source.count()
    assert parts.rejected.count() == 0
    assert train.select("FlightDate").intersect(validation.select("FlightDate")).count() == 0
    assert validation.select("FlightDate").intersect(test.select("FlightDate")).count() == 0
    stats = [
        calculate_split_statistics(part, name)
        for part, name in ((train, "train"), (validation, "validation"), (test, "test"))
    ]
    assert [(item.total_flights, item.delayed_flights, item.delay_rate) for item in stats] == [
        (3, 1, 1 / 3),
        (2, 1, 0.5),
        (3, 2, 2 / 3),
    ]
    assert all(item.total_flights == item.delayed_flights + item.on_time_flights for item in stats)


def test_boundaries_and_rejected_dates(spark):
    values = [
        "2022-12-31",
        "2023-01-01",
        "2023-12-31",
        "2024-01-01",
        "2024-06-30",
        "2024-07-01",
        "2024-12-31",
        "2025-01-01",
        None,
        "",
        "invalid-date",
    ]
    frame = spark.createDataFrame([(value,) for value in values], "FlightDate STRING")
    parts = split_by_time(frame)
    assert [row.FlightDate.isoformat() for row in parts.train.collect()] == [
        "2023-01-01",
        "2023-12-31",
    ]
    assert [row.FlightDate.isoformat() for row in parts.validation.collect()] == [
        "2024-01-01",
        "2024-06-30",
    ]
    assert [row.FlightDate.isoformat() for row in parts.test.collect()] == [
        "2024-07-01",
        "2024-12-31",
    ]
    reasons = {
        row["source_flight_date"]: row["rejection_reason"] for row in parts.rejected.collect()
    }
    assert reasons[None] == "missing_date"
    assert reasons[""] == "missing_date"
    assert reasons["invalid-date"] == "invalid_date"
    assert parts.rejected.filter("rejection_reason = 'missing_date'").count() == 2
    assert parts.rejected.filter("rejection_reason = 'out_of_period'").count() == 2


def test_invalid_input_and_empty_stats(spark):
    with pytest.raises(ValueError, match="FlightDate"):
        split_by_time(spark.createDataFrame([(1,)], ["other"]))
    empty = spark.createDataFrame([], "FlightDate DATE, ArrDel15 INT")
    stats = calculate_split_statistics(empty, "empty")
    assert stats.total_flights == 0
    assert stats.delay_rate is None
    assert set(FEATURE_COLUMNS).isdisjoint(EXCLUDED_FROM_FEATURES)
    assert {"FlightDate", "ArrDel15", "Flight_Number_Reporting_Airline"}.isdisjoint(FEATURE_COLUMNS)


def test_train_features_do_not_depend_on_future_rows(spark, fixture_rows):
    source = spark.createDataFrame(fixture_rows).withColumn("FlightDate", F.to_date("FlightDate"))
    original_train = transform_features(split_by_time(source).train).select(*FEATURE_COLUMNS)
    future = source.filter(F.col("FlightDate") >= "2024-07-01")
    extended = transform_features(split_by_time(source.unionByName(future)).train).select(
        *FEATURE_COLUMNS
    )
    assert original_train.exceptAll(extended).count() == 0
    assert extended.exceptAll(original_train).count() == 0


def test_statistics_reject_invalid_labels(spark):
    frame = spark.createDataFrame([(date(2023, 1, 1), None)], "FlightDate DATE, ArrDel15 INT")
    with pytest.raises(ValueError, match="binary"):
        calculate_split_statistics(frame, "train")
