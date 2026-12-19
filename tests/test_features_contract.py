from datetime import date

from pyspark.sql import functions as F

from flight_delay.features import FEATURE_COLUMNS, transform_features


def test_features_are_independent_of_target_and_forbidden_fields(spark):
    schema = """
        FlightDate DATE, DayOfWeek INT, Reporting_Airline STRING,
        Flight_Number_Reporting_Airline STRING, OriginAirportID INT,
        DestAirportID INT, CRSDepTime STRING, CRSArrTime STRING,
        CRSElapsedTime DOUBLE, Distance DOUBLE, ArrDel15 INT,
        Cancelled INT, Diverted INT
    """
    rows = [
        (
            date(2023, 1, 2),
            1,
            "AA",
            "100",
            10,
            20,
            "0800",
            "1000",
            120.0,
            500.0,
            0,
            0,
            0,
        ),
        (
            date(2023, 1, 3),
            2,
            "DL",
            "200",
            20,
            10,
            "0900",
            "1100",
            120.0,
            500.0,
            1,
            0,
            0,
        ),
    ]
    source = spark.createDataFrame(rows, schema)
    prepared = transform_features(source)
    changed = transform_features(source.withColumn("ArrDel15", 1 - F.col("ArrDel15")))

    assert tuple(prepared.columns) == (*FEATURE_COLUMNS, "FlightDate", "ArrDel15")
    assert {"FlightDate", "ArrDel15", "Cancelled", "Diverted"}.isdisjoint(FEATURE_COLUMNS)

    # Сравниваем рейсы по маршруту и дате, независимо от порядка строк Spark.
    def by_flight(frame):
        return sorted(
            (row.FlightDate, row.route, row.ArrDel15, tuple(row[c] for c in FEATURE_COLUMNS))
            for row in frame.collect()
        )

    original = by_flight(prepared)
    assert [(day, route, label) for day, route, label, _ in original] == [
        (date(2023, 1, 2), "10->20", 0),
        (date(2023, 1, 3), "20->10", 1),
    ]
    assert by_flight(changed) == [
        (day, route, 1 - label, features) for day, route, label, features in original
    ]
