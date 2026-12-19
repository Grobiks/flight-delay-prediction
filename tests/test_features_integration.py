"""Интеграционная проверка feature engineering на полной выборке за 02.01.2023.

Тест использует schema_sample.parquet из задачи №9:
18 075 исходных рейсов, из которых после тех же правил очистки,
что используются в notebooks/cleaning/clean_bts.py, должно остаться 17 100.
"""

from pathlib import Path
from runpy import run_path

import pytest
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from flight_delay.columns import SCHEDULE_COLUMNS, TARGET
from flight_delay.features import FEATURE_COLUMNS, transform_features


@pytest.fixture(scope="module")
def spark():
    session = (
        SparkSession.builder.master("local[1]")
        .appName("test-feature-engineering-integration")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )
    yield session
    session.stop()


def _schema_sample_path() -> Path:
    """Путь к полному Parquet-примеру, поставляемому вместе с проектом."""
    project_root = Path(__file__).resolve().parents[1]
    return (
        project_root / "runs" / "schema_sample" / "team13-schema-sample" / "schema_sample.parquet"
    )


def _prepare_cleaned_sample(spark, sample_path: Path):
    """Повторяет правила отбора из clean_bts.py для однодневного примера."""
    cleaning_script = (
        Path(__file__).resolve().parents[1] / "notebooks" / "cleaning" / "clean_bts.py"
    )
    cleaning_namespace = run_path(str(cleaning_script))
    reason_sql = cleaning_namespace["reason_sql"]

    raw = spark.read.parquet(str(sample_path))

    required = set(SCHEDULE_COLUMNS) | {
        TARGET,
        "Cancelled",
        "Diverted",
    }
    missing = required - set(raw.columns)
    assert not missing, f"В schema_sample.parquet отсутствуют колонки: {sorted(missing)}"

    # Для sample используется один день — 2 января 2023 года.
    # Проверки даты и времени соответствуют clean_bts.py.
    date_ok = F.col("FlightDate").isNotNull() & (
        ((F.dayofweek("FlightDate") + 5) % 7) + 1 == F.col("DayOfWeek")
    )

    clock_pattern = r"^(([01][0-9]|2[0-3])[0-5][0-9]|2400)$"
    time_ok = F.col("CRSDepTime").rlike(clock_pattern) & F.col("CRSArrTime").rlike(clock_pattern)

    classified = (
        raw.withColumn("date_ok", F.coalesce(date_ok, F.lit(False)))
        .withColumn("time_ok", F.coalesce(time_ok, F.lit(False)))
        .withColumn("reason", F.expr(reason_sql()))
    )

    return raw, classified


def test_full_17100_flight_sample_feature_transformation(spark):
    """Все 17 100 рейсов проходят transform_features без потери строк и меток."""
    sample_path = _schema_sample_path()
    assert sample_path.is_dir(), (
        f"Не найден полный набор schema_sample.parquet. Ожидаемый путь: {sample_path}"
    )

    raw, classified = _prepare_cleaned_sample(spark, sample_path)

    # Контроль размера исходной однодневной выборки из BTS.
    assert raw.count() == 18_075

    reason_counts = {
        row["reason"]: row["count"] for row in classified.groupBy("reason").count().collect()
    }

    # Проверяем не только итог, но и ожидаемые причины исключения.
    assert reason_counts == {
        "cancelled": 796,
        "diverted": 179,
        "kept": 17_100,
    }

    cleaned = classified.filter(F.col("reason") == "kept").select(
        *SCHEDULE_COLUMNS,
        TARGET,
    )

    assert cleaned.count() == 17_100

    X, y = transform_features(cleaned)

    # Полнота преобразования: ни одна строка не потеряна ни в X, ни в y.
    assert X.count() == 17_100
    assert y.count() == 17_100
    assert tuple(X.columns) == FEATURE_COLUMNS
    assert y.columns == [TARGET]

    # Распределение целевой переменной до и после преобразования совпадает.
    source_target_counts = {
        row[TARGET]: row["count"] for row in cleaned.groupBy(TARGET).count().collect()
    }
    transformed_target_counts = {
        row[TARGET]: row["count"] for row in y.groupBy(TARGET).count().collect()
    }

    assert source_target_counts == transformed_target_counts
    assert sum(transformed_target_counts.values()) == 17_100

    # После очистки все признаки, обязательные для этой выборки, заполнены.
    for column in FEATURE_COLUMNS:
        assert X.filter(F.col(column).isNull()).count() == 0, (
            f"В признаке {column} обнаружены NULL после преобразования"
        )
