"""Feature engineering for BTS flight delay prediction."""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from flight_delay.columns import SCHEDULE_COLUMNS, TARGET

# Признаки, которые должны поступать на вход обеих моделей.
FEATURE_COLUMNS = (
    "departure_hour",
    "month",
    "day_of_week",
    "is_weekend",
    "season",
    "route",
    "Reporting_Airline",
    "OriginAirportID",
    "DestAirportID",
    "Distance",
    "CRSElapsedTime",
)

# Временные и служебные поля, которые нельзя передавать модели.
EXCLUDED_FROM_FEATURES = (
    "FlightDate",
    TARGET,
    "Cancelled",
    "Diverted",
    "Flight_Number_Reporting_Airline",
    "CRSArrTime",
)


def transform_features(df: DataFrame) -> tuple[DataFrame, DataFrame]:
    """Build model features and target from cleaned BTS flight records.

    The function does not fit category encoders or calculate statistics.
    It is safe to apply before a time-based split. Any learned encoders
    must be fitted later on the training partition only.

    Args:
        df: Cleaned Spark DataFrame.

    Returns:
        Tuple (X, y), preserving the original row count
        and row-level correspondence.
    """
    required_columns = set(SCHEDULE_COLUMNS) | {TARGET}

    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    # Плановое местное время вылета.
    # Значение 2400 соответствует полуночи.
    dep_time = F.trim(F.col("CRSDepTime"))

    valid_time = dep_time.rlike(r"^([01]\d|2[0-3])[0-5]\d$") | (dep_time == "2400")

    departure_hour = (
        F.when(dep_time == "2400", F.lit(0))
        .when(valid_time, F.substring(dep_time, 1, 2).cast("int"))
        .otherwise(F.lit(None).cast("int"))
    )

    # Дата используется только для вычисления календарных признаков
    # и не включается в итоговую матрицу X.
    flight_date = F.to_date("FlightDate")

    month = F.month(flight_date)

    # Приводим нумерацию Spark (Sunday=1) к BTS (Monday=1).
    spark_day_of_week = F.dayofweek(flight_date)

    day_of_week = (((spark_day_of_week + 5) % 7) + 1).cast("int")

    is_weekend = F.when(day_of_week.isin(6, 7), 1).otherwise(0)

    season = (
        F.when(month.isin(12, 1, 2), "winter")
        .when(month.isin(3, 4, 5), "spring")
        .when(month.isin(6, 7, 8), "summer")
        .when(month.isin(9, 10, 11), "autumn")
        .otherwise(None)
    )

    # Маршрут направленный: A -> B и B -> A различаются.
    route = F.concat_ws(
        "->",
        F.coalesce(F.col("OriginAirportID").cast("string"), F.lit("__UNKNOWN__")),
        F.coalesce(F.col("DestAirportID").cast("string"), F.lit("__UNKNOWN__")),
    )

    prepared = df.select(
        departure_hour.alias("departure_hour"),
        month.alias("month"),
        day_of_week.alias("day_of_week"),
        is_weekend.alias("is_weekend"),
        season.alias("season"),
        route.alias("route"),
        F.coalesce(
            F.col("Reporting_Airline").cast("string"),
            F.lit("__UNKNOWN__"),
        ).alias("Reporting_Airline"),
        F.coalesce(
            F.col("OriginAirportID").cast("string"),
            F.lit("__UNKNOWN__"),
        ).alias("OriginAirportID"),
        F.coalesce(
            F.col("DestAirportID").cast("string"),
            F.lit("__UNKNOWN__"),
        ).alias("DestAirportID"),
        F.col("Distance").cast("double").alias("Distance"),
        F.col("CRSElapsedTime").cast("double").alias("CRSElapsedTime"),
        F.col(TARGET).cast("int").alias(TARGET),
    )

    X = prepared.select(*FEATURE_COLUMNS)
    y = prepared.select(TARGET)

    return X, y
