"""Explicit integration check against the 18,075-row BTS schema sample.

Run:
  FLIGHT_DELAY_SCHEMA_SAMPLE=/path/to/schema_sample.parquet \
    python -m pytest -m integration -o addopts='' tests/test_features_integration.py
"""

import os
from pathlib import Path

import pytest
from pyspark.sql import functions as F

from flight_delay.columns import SCHEDULE_COLUMNS, TARGET
from flight_delay.features import FEATURE_COLUMNS, transform_features

pytestmark = pytest.mark.integration


def _sample_path() -> Path:
    configured = os.environ.get("FLIGHT_DELAY_SCHEMA_SAMPLE")
    if not configured:
        pytest.skip("Set FLIGHT_DELAY_SCHEMA_SAMPLE to run the full 17,100-row check.")
    path = Path(configured)
    if not path.exists():
        pytest.fail(f"Schema sample does not exist: {path}")
    return path


def test_full_17100_flight_sample_feature_transformation(spark):
    raw = spark.read.parquet(str(_sample_path()))
    assert raw.count() == 18_075

    date_ok = F.col("FlightDate").isNotNull() & (
        ((F.dayofweek("FlightDate") + 5) % 7 + 1) == F.col("DayOfWeek")
    )
    clock = r"^(([01][0-9]|2[0-3])[0-5][0-9]|2400)$"
    time_ok = F.col("CRSDepTime").rlike(clock) & F.col("CRSArrTime").rlike(clock)

    # Keep this ordered CASE identical to FILTERS in clean_bts.py.
    reason = F.expr("""
        CASE
          WHEN Cancelled = 1 THEN 'cancelled'
          WHEN Diverted = 1 THEN 'diverted'
          WHEN Cancelled IS NULL OR Diverted IS NULL THEN 'unknown_status'
          WHEN ArrDel15 IS NULL THEN 'missing_label'
          WHEN FlightDate IS NULL OR NOT date_ok THEN 'invalid_date'
          WHEN NOT time_ok THEN 'invalid_time'
          WHEN CRSElapsedTime IS NULL OR NOT (CRSElapsedTime > 0) THEN 'invalid_duration'
          WHEN OriginAirportID IS NULL OR DestAirportID IS NULL OR Distance IS NULL
            OR Distance <= 0 OR Reporting_Airline IS NULL
            OR TRIM(Reporting_Airline) = '' THEN 'invalid_route'
          ELSE 'kept'
        END
    """)
    classified = (
        raw.withColumn("date_ok", F.coalesce(date_ok, F.lit(False)))
        .withColumn("time_ok", F.coalesce(time_ok, F.lit(False)))
        .withColumn("reason", reason)
    )
    counts = {row["reason"]: row["count"] for row in classified.groupBy("reason").count().collect()}
    assert counts.get("cancelled", 0) == 796
    assert counts.get("diverted", 0) == 179
    assert counts.get("kept", 0) == 17_100
    assert sum(counts.values()) == 18_075

    cleaned = classified.filter("reason = 'kept'").select(
        *SCHEDULE_COLUMNS, "Flight_Number_Reporting_Airline", TARGET
    )
    assert cleaned.count() == 17_100

    X = transform_features(cleaned)
    assert X.count() == 17_100
    assert tuple(column for column in X.columns if column in FEATURE_COLUMNS) == FEATURE_COLUMNS

    # The label multiset is identical before and after transformation.
    before = cleaned.groupBy(TARGET).count().orderBy(TARGET).collect()
    after = X.groupBy(TARGET).count().orderBy(TARGET).collect()
    assert [(r[TARGET], r["count"]) for r in before] == [(r[TARGET], r["count"]) for r in after]

    # Forbidden/post-event fields must never enter model features.
    forbidden = {
        TARGET,
        "Cancelled",
        "Diverted",
        "FlightDate",
        "Flight_Number_Reporting_Airline",
        "CRSArrTime",
    }
    assert forbidden.isdisjoint(set(X.columns) - {"FlightDate", TARGET})

    # Target perturbation must not change any feature values (no target leakage).
    flipped = cleaned.withColumn(TARGET, 1 - F.col(TARGET))
    X_flipped = transform_features(flipped)
    assert X.select(*FEATURE_COLUMNS).exceptAll(X_flipped.select(*FEATURE_COLUMNS)).count() == 0
    assert X_flipped.select(*FEATURE_COLUMNS).exceptAll(X.select(*FEATURE_COLUMNS)).count() == 0

    for column in FEATURE_COLUMNS:
        assert X.filter(F.col(column).isNull()).count() == 0, column
