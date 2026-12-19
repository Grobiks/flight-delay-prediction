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
            0,
            0,
            0,
        ),
    ]
    source = spark.createDataFrame(rows, schema)
    X, y = transform_features(source)

    changed_target = source.withColumn("ArrDel15", 1 - F.col("ArrDel15"))
    X_changed, y_changed = transform_features(changed_target)

    assert tuple(X.columns) == FEATURE_COLUMNS
    assert X.exceptAll(X_changed).count() == 0
    assert X_changed.exceptAll(X).count() == 0
    assert y.exceptAll(y_changed).count() == 2

    # Both outputs preserve cardinality; y contains only the label.
    assert X.count() == y.count() == 2
    assert y.columns == ["ArrDel15"]
