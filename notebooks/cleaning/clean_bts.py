"""Подготовить выборку завершённых рейсов и сверить потери по месяцам."""

import csv
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

KEY = [
    "FlightDate",
    "Reporting_Airline",
    "Flight_Number_Reporting_Airline",
    "OriginAirportID",
    "DestAirportID",
    "CRSDepTime",
]
FLAGS = ("Cancelled", "Diverted", "ArrDel15")

# Первый подходящий фильтр определяет причину исключения.
FILTERS = [
    ("cancelled", "Cancelled = 1"),
    ("diverted", "Diverted = 1"),
    ("unknown_status", "Cancelled IS NULL OR Diverted IS NULL"),
    ("missing_label", "ArrDel15 IS NULL"),
    ("invalid_date", "FlightDate IS NULL OR NOT date_ok"),
    ("invalid_time", "NOT time_ok"),
    ("invalid_duration", "CRSElapsedTime IS NULL OR NOT (CRSElapsedTime > 0)"),
    (
        "invalid_route",
        "OriginAirportID IS NULL OR DestAirportID IS NULL OR Distance IS NULL "
        "OR Distance <= 0 OR Reporting_Airline IS NULL OR TRIM(Reporting_Airline) = ''",
    ),
]


def reason_sql():
    rules = [f"WHEN {condition} THEN '{name}'" for name, condition in FILTERS]
    return "CASE " + " ".join(rules) + " ELSE 'kept' END"


def waterfall(counts, expected):
    remaining = expected
    steps = []
    for name, _ in FILTERS:
        removed = counts.get(name, 0)
        remaining -= removed
        steps.append({"reason": name, "removed": removed, "remaining": remaining})
    if remaining != counts.get("kept", 0) or sum(counts.values()) != expected:
        raise ValueError(f"Расходится баланс строк: {counts}, ожидалось {expected}")
    return steps


def read_source(spark, manifest, quality):
    from pyspark.sql import functions as F
    from pyspark.sql.types import StringType, StructField, StructType

    records = json.loads(manifest.read_text(encoding="utf-8"))["months"]
    expected = {row["period"]: row["rows"] for row in quality["months"]}
    if (
        len(records) != 24
        or len(expected) != 24
        or expected != {row["period"]: row["rows"] for row in records}
    ):
        raise ValueError("Разные периоды или размеры выгрузки в BTS и quality.json")

    paths = []
    header = None
    types = quality["schema"]
    for row in records:
        path = manifest.parent / row["file"]
        with path.open(encoding="utf-8-sig", newline="") as stream:
            fields = next(csv.reader(stream))
        if fields[-1] == "":
            fields[-1] = "_trailing"
        if header is None:
            header = fields
        if (
            fields != header
            or not types.keys() <= set(fields)
            or path.stat().st_size != row["csv_bytes"]
        ):
            raise ValueError(f"Проверьте файл {path.name}")
        paths.append(str(path))

    schema = StructType([StructField(name, StringType()) for name in header])
    raw = spark.read.schema(schema).option("header", True).option("mode", "FAILFAST").csv(paths)
    period = F.regexp_extract(F.input_file_name(), r"flights_(\d{4}-\d{2})\.csv$", 1)
    columns = []
    for name, dtype in types.items():
        if name in FLAGS:
            value = F.when(F.col(name).rlike(r"^[01](\.0+)?$"), F.substring(name, 1, 1).cast("int"))
        else:
            value = F.expr(f"try_cast(`{name}` as {dtype})")
        if dtype == "double":
            value = F.when(F.abs(value) < float("inf"), value)
        columns.append(value.alias(name))
    frame = raw.select(period.alias("period"), *columns)
    date_ok = (F.date_format("FlightDate", "yyyy-MM") == F.col("period")) & (
        (F.dayofweek("FlightDate") + 5) % 7 + 1 == F.col("DayOfWeek")
    )
    clock = r"^(([01][0-9]|2[0-3])[0-5][0-9]|2400)$"
    time_ok = F.col("CRSDepTime").rlike(clock) & F.col("CRSArrTime").rlike(clock)
    return (
        frame.withColumn("date_ok", F.coalesce(date_ok, F.lit(False)))
        .withColumn("time_ok", F.coalesce(time_ok, F.lit(False)))
        .withColumn("reason", F.expr(reason_sql()))
    )


def audit(frame, quality):
    from pyspark.sql import functions as F

    groups = frame.groupBy("period", "Cancelled", "Diverted", "ArrDel15", "reason").count()
    monthly = {row["period"]: Counter() for row in quality["months"]}
    totals = Counter()
    combinations = []
    for row in groups.orderBy("period", "reason", *FLAGS).collect():
        combinations.append(row.asDict())
        monthly[row.period][row.reason] += row["count"]
        totals[row.reason] += row["count"]

    months = []
    for row in quality["months"]:
        period = row["period"]
        missing = sum(
            item["count"]
            for item in combinations
            if item["period"] == period and item["ArrDel15"] is None
        )
        if missing != row["missing_ArrDel15"] + row["invalid_ArrDel15"]:
            raise ValueError(f"Изменилось число неизвестных меток за {period}")
        steps = waterfall(monthly[period], row["rows"])
        months.append({"period": period, "input": row["rows"], "steps": steps})
    steps = waterfall(totals, quality["totals"]["rows"])

    # Совпадение по расписанию само по себе не доказывает повтор исходной записи.
    repeated = (
        frame.groupBy(*KEY)
        .agg(
            F.count("*").alias("copies"),
            F.sum(F.when(F.col("reason") == "kept", 1).otherwise(0)).alias("kept"),
            F.countDistinct("ArrDel15").alias("labels"),
        )
        .filter("copies > 1")
    )
    duplicates = (
        repeated.agg(
            F.count("*").alias("groups"),
            F.count(F.when(F.col("kept") > 1, 1)).alias("groups_after_filters"),
            F.count(F.when(F.col("labels") > 1, 1)).alias("conflicting_labels"),
        )
        .first()
        .asDict()
    )
    midnight = (
        frame.filter("CRSDepTime = '2400' OR CRSArrTime = '2400'")
        .select(*KEY, "CRSArrTime", "reason")
        .limit(20)
        .collect()
    )
    return {
        "input": quality["totals"]["rows"],
        "steps": steps,
        "kept": totals["kept"],
        "months": months,
        "status_counts": combinations,
        "schedule_duplicates": duplicates,
        "midnight_examples": [r.asDict() for r in midnight],
    }


def clean(spark, manifest, quality, output):
    from pyspark import StorageLevel

    frame = read_source(spark, manifest, quality).persist(StorageLevel.DISK_ONLY)
    try:
        report = audit(frame, quality)
        print(report["steps"], report["schedule_duplicates"], flush=True)
        cleaned = frame.filter("reason = 'kept'").select(*quality["schema"])
        destination = str(output / "cleaned.parquet")
        cleaned.write.mode("overwrite").parquet(destination)
        written = spark.read.parquet(destination)
        labels = {
            row.ArrDel15: row["count"] for row in written.groupBy("ArrDel15").count().collect()
        }
        if sum(labels.values()) != report["kept"] or written.dtypes != cleaned.dtypes:
            raise ValueError("Итоговый Parquet отличается от подготовленной выборки")
        report["classes"] = labels
        (output / "cleaning.json").write_text(
            json.dumps(report, indent=2, default=str), encoding="utf-8"
        )
    finally:
        frame.unpersist()


def main():
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "pyspark==3.5.5", "jdk4py==17.0.9.2"],
        check=True,
    )
    from jdk4py import JAVA_HOME

    os.environ["JAVA_HOME"] = str(JAVA_HOME)
    from pyspark.sql import SparkSession

    inputs = Path("/kaggle/input")
    (manifest,) = inputs.rglob("bts/manifest.json")
    (profile,) = inputs.rglob("quality.json")
    quality = json.loads(profile.read_text(encoding="utf-8"))
    spark = (
        SparkSession.builder.master("local[2]")
        .appName("BTS cleaning")
        .config("spark.sql.shuffle.partitions", "64")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )
    try:
        clean(spark, manifest, quality, Path("/kaggle/working"))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
