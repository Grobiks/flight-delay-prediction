from datetime import date

import pytest
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from flight_delay.features import FEATURE_COLUMNS, transform_features


@pytest.fixture(scope="module")
def spark():
    session = (
        SparkSession.builder.master("local[1]")
        .appName("test-feature-engineering")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


@pytest.fixture
def sample_df(spark):
    schema = """
        FlightDate DATE,
        DayOfWeek INT,
        Reporting_Airline STRING,
        Flight_Number_Reporting_Airline STRING,
        OriginAirportID INT,
        DestAirportID INT,
        CRSDepTime STRING,
        CRSArrTime STRING,
        CRSElapsedTime DOUBLE,
        Distance DOUBLE,
        ArrDel15 INT,
        Cancelled INT,
        Diverted INT
    """

    rows = [
        (
            date(2023, 1, 2),
            1,
            "AA",
            "100",
            12478,
            12892,
            "0000",
            "0130",
            90.0,
            500.0,
            0,
            0,
            0,
        ),
        (
            date(2023, 1, 2),
            1,
            "AA",
            "101",
            12478,
            12892,
            "0800",
            "0930",
            90.0,
            500.0,
            1,
            0,
            0,
        ),
        (
            date(2023, 1, 2),
            1,
            "DL",
            "200",
            10397,
            12892,
            "2359",
            "0120",
            141.0,
            700.0,
            0,
            0,
            0,
        ),
        (
            date(2023, 1, 2),
            1,
            "DL",
            "201",
            10397,
            12892,
            "2400",
            "0130",
            90.0,
            700.0,
            1,
            0,
            0,
        ),
    ]

    return spark.createDataFrame(rows, schema)


def test_time_conversion(sample_df):
    X, _ = transform_features(sample_df)

    hours = [row.departure_hour for row in X.select("departure_hour").collect()]

    # Spark не гарантирует порядок строк без orderBy.
    assert sorted(hours) == [0, 0, 8, 23]


def test_feature_columns(sample_df):
    X, y = transform_features(sample_df)

    assert tuple(X.columns) == FEATURE_COLUMNS
    assert y.columns == ["ArrDel15"]

    forbidden = {
        "FlightDate",
        "ArrDel15",
        "Cancelled",
        "Diverted",
        "Flight_Number_Reporting_Airline",
        "CRSArrTime",
    }

    assert forbidden.isdisjoint(X.columns)


def test_row_and_target_preservation(sample_df):
    X, y = transform_features(sample_df)

    assert X.count() == sample_df.count()
    assert y.count() == sample_df.count()

    before = sample_df.groupBy("ArrDel15").count().orderBy("ArrDel15").collect()
    after = y.groupBy("ArrDel15").count().orderBy("ArrDel15").collect()

    assert [(r["ArrDel15"], r["count"]) for r in before] == [
        (r["ArrDel15"], r["count"]) for r in after
    ]


def test_season_boundaries(spark):
    schema = """
        FlightDate DATE,
        DayOfWeek INT,
        Reporting_Airline STRING,
        Flight_Number_Reporting_Airline STRING,
        OriginAirportID INT,
        DestAirportID INT,
        CRSDepTime STRING,
        CRSArrTime STRING,
        CRSElapsedTime DOUBLE,
        Distance DOUBLE,
        ArrDel15 INT,
        Cancelled INT,
        Diverted INT
    """

    dates = [
        (date(2023, 2, 28), 2),
        (date(2023, 3, 1), 3),
        (date(2023, 5, 31), 3),
        (date(2023, 6, 1), 4),
        (date(2023, 8, 31), 4),
        (date(2023, 9, 1), 5),
        (date(2023, 11, 30), 4),
        (date(2023, 12, 1), 5),
    ]

    rows = [
        (
            flight_date,
            dow,
            "AA",
            "100",
            12478,
            12892,
            "0800",
            "1000",
            120.0,
            500.0,
            0,
            0,
            0,
        )
        for flight_date, dow in dates
    ]

    source = spark.createDataFrame(rows, schema)
    X, _ = transform_features(source)

    actual = [row.season for row in X.select("month", "season").orderBy("month").collect()]

    assert actual == [
        "winter",
        "spring",
        "spring",
        "summer",
        "summer",
        "autumn",
        "autumn",
        "winter",
    ]


def test_weekend(spark):
    # В BTS: Monday = 1, ..., Saturday = 6, Sunday = 7.
    schema = """
        FlightDate DATE,
        DayOfWeek INT,
        Reporting_Airline STRING,
        Flight_Number_Reporting_Airline STRING,
        OriginAirportID INT,
        DestAirportID INT,
        CRSDepTime STRING,
        CRSArrTime STRING,
        CRSElapsedTime DOUBLE,
        Distance DOUBLE,
        ArrDel15 INT,
        Cancelled INT,
        Diverted INT
    """

    rows = [
        (
            date(2023, 1, 6),
            5,
            "AA",
            "100",
            1,
            2,
            "0800",
            "1000",
            120.0,
            500.0,
            0,
            0,
            0,
        ),  # Friday
        (
            date(2023, 1, 7),
            6,
            "AA",
            "101",
            1,
            2,
            "0800",
            "1000",
            120.0,
            500.0,
            0,
            0,
            0,
        ),  # Saturday
        (
            date(2023, 1, 8),
            7,
            "AA",
            "102",
            1,
            2,
            "0800",
            "1000",
            120.0,
            500.0,
            0,
            0,
            0,
        ),  # Sunday
    ]

    source = spark.createDataFrame(rows, schema)
    X, _ = transform_features(source)

    actual = [
        (row.day_of_week, row.is_weekend)
        for row in X.select("day_of_week", "is_weekend").orderBy("day_of_week").collect()
    ]

    assert actual == [(5, 0), (6, 1), (7, 1)]


def test_unknown_categories(spark):
    schema = """
        FlightDate DATE,
        DayOfWeek INT,
        Reporting_Airline STRING,
        Flight_Number_Reporting_Airline STRING,
        OriginAirportID INT,
        DestAirportID INT,
        CRSDepTime STRING,
        CRSArrTime STRING,
        CRSElapsedTime DOUBLE,
        Distance DOUBLE,
        ArrDel15 INT,
        Cancelled INT,
        Diverted INT
    """

    rows = [
        (
            date(2023, 1, 2),
            1,
            None,
            "100",
            None,
            12892,
            "0800",
            "1000",
            120.0,
            500.0,
            0,
            0,
            0,
        )
    ]

    source = spark.createDataFrame(rows, schema)
    X, _ = transform_features(source)

    row = X.first()

    assert row.Reporting_Airline == "__UNKNOWN__"
    assert row.OriginAirportID == "__UNKNOWN__"
    assert row.DestAirportID == "12892"
    assert row.route == "__UNKNOWN__->12892"


def test_invalid_departure_time_becomes_null(sample_df):
    source = sample_df.withColumn(
        "CRSDepTime",
        F.lit("1260"),
    )

    X, _ = transform_features(source)

    assert X.filter(F.col("departure_hour").isNull()).count() == 4


def test_missing_required_column(sample_df):
    source = sample_df.drop("Distance")

    with pytest.raises(ValueError, match="Missing required columns"):
        transform_features(source)


def test_unseen_airport_category(sample_df):
    """Аэропорт, отсутствующий в train, сохраняется как отдельная категория в test."""
    train = sample_df
    test = sample_df.limit(1).withColumn(
        "OriginAirportID",
        F.lit(99999),
    )

    X_train, _ = transform_features(train)
    X_test, y_test = transform_features(test)

    train_airports = {row[0] for row in X_train.select("OriginAirportID").distinct().collect()}
    train_airports.update(row[0] for row in X_train.select("DestAirportID").distinct().collect())

    test_row = X_test.first()

    assert "99999" not in train_airports
    assert test_row.OriginAirportID == "99999"
    assert test_row.DestAirportID == "12892"
    assert test_row.route == "99999->12892"
    assert X_test.count() == 1
    assert y_test.count() == 1
