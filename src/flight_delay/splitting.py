"""Deterministic date-based dataset splitting and split diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from flight_delay.columns import TARGET


@dataclass(frozen=True)
class TimeSplit:
    train: DataFrame
    validation: DataFrame
    test: DataFrame
    rejected: DataFrame


@dataclass(frozen=True)
class SplitStatistics:
    split: str
    min_date: object
    max_date: object
    total_flights: int
    delayed_flights: int
    on_time_flights: int
    delay_rate: float | None


def split_by_time(df: DataFrame) -> TimeSplit:
    """Split records into fixed date ranges; retain unassignable rows with reasons."""
    if "FlightDate" not in df.columns:
        raise ValueError("Missing required column: FlightDate")

    original = F.col("FlightDate")

    # Preserve the original value before normalizing FlightDate.
    source_column = "__split_source_flight_date"
    while source_column in df.columns:
        source_column += "_"

    staged = df.withColumn(source_column, original)
    source = F.col(source_column)

    as_string = source.cast("string")
    parsed = F.to_date(source)

    normalized = staged.withColumn("FlightDate", parsed)

    missing = source.isNull() | (F.trim(as_string) == "")

    reason = (
        F.when(missing, "missing_date")
        .when(parsed.isNull(), "invalid_date")
        .when(
            (parsed < F.lit("2023-01-01").cast("date"))
            | (parsed >= F.lit("2025-01-01").cast("date")),
            "out_of_period",
        )
    )

    rejected = (
        normalized.withColumn("source_flight_date", source)
        .withColumn("rejection_reason", reason)
        .filter(F.col("rejection_reason").isNotNull())
        .drop(source_column)
    )

    # Remove the temporary column from all regular splits.
    normalized = normalized.drop(source_column)

    def select(start: str, end: str) -> DataFrame:
        return normalized.filter(
            (F.col("FlightDate") >= F.lit(start).cast("date"))
            & (F.col("FlightDate") < F.lit(end).cast("date"))
        )

    return TimeSplit(
        train=select("2023-01-01", "2024-01-01"),
        validation=select("2024-01-01", "2024-07-01"),
        test=select("2024-07-01", "2025-01-01"),
        rejected=rejected,
    )


def calculate_split_statistics(df: DataFrame, split_name: str) -> SplitStatistics:
    """Calculate date and binary-target statistics, rejecting invalid labels."""
    required = {"FlightDate", TARGET}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    label = F.col(TARGET).cast("int")
    invalid = df.filter(label.isNull() | ~label.isin(0, 1)).limit(1).count()
    if invalid:
        raise ValueError(f"{TARGET} must contain only non-null binary values 0 and 1")

    row = df.agg(
        F.min(F.to_date("FlightDate")).alias("min_date"),
        F.max(F.to_date("FlightDate")).alias("max_date"),
        F.count(F.lit(1)).alias("total"),
        F.sum(F.when(label == 1, 1).otherwise(0)).alias("delayed"),
        F.sum(F.when(label == 0, 1).otherwise(0)).alias("on_time"),
    ).first()
    total = row.total
    delayed = row.delayed or 0
    on_time = row.on_time or 0
    return SplitStatistics(
        split=split_name,
        min_date=row.min_date,
        max_date=row.max_date,
        total_flights=total,
        delayed_flights=delayed,
        on_time_flights=on_time,
        delay_rate=delayed / total if total else None,
    )
