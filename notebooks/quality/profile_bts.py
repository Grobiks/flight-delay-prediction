"""Проверка месячных CSV из результата Flight Delay Team 13 BTS."""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

TYPES = {
    "FlightDate": "date",
    "DayOfWeek": "int",
    "Reporting_Airline": "string",
    "Flight_Number_Reporting_Airline": "string",
    "OriginAirportID": "int",
    "DestAirportID": "int",
    "CRSDepTime": "string",
    "CRSArrTime": "string",
    "CRSElapsedTime": "double",
    "Distance": "double",
    "ArrDel15": "int",
    "Cancelled": "int",
    "Diverted": "int",
}
TIMES = ("CRSDepTime", "CRSArrTime")
FLAGS = ("ArrDel15", "Cancelled", "Diverted")
CLOCK_PATTERN = r"^([01][0-9]|2[0-3])[0-5][0-9]$"


def check_sources(manifest: Path):
    records = json.loads(manifest.read_text(encoding="utf-8"))["months"]
    expected = [f"{year}-{month:02d}" for year in (2023, 2024) for month in range(1, 13)]
    if [row["period"] for row in records] != expected:
        raise ValueError("Нарушена последовательность месяцев BTS")

    paths = []
    header = None
    for row in records:
        path = manifest.parent / f"flights_{row['period']}.csv"
        if path.name != row["file"] or path.stat().st_size != row["csv_bytes"]:
            raise ValueError(f"Файл отличается от манифеста: {path}")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            fields = next(csv.reader(stream))
        if fields[-1] == "":
            fields[-1] = "_trailing"
        if header is None:
            header = fields
        if fields != header or len(set(fields)) != len(fields) or not TYPES.keys() <= set(fields):
            raise ValueError(f"Изменилась схема: {path.name}")
        paths.append(str(path))
    return records, paths, header


def profile(spark, manifest: Path, output: Path):
    from pyspark.sql import functions as F
    from pyspark.sql.types import StringType, StructField, StructType

    records, paths, fields = check_sources(manifest)
    schema = StructType([StructField(name, StringType()) for name in fields])
    period = F.regexp_extract(F.input_file_name(), r"flights_(\d{4}-\d{2})\.csv$", 1)
    raw = spark.read.schema(schema).option("header", True).option("mode", "FAILFAST").csv(paths)
    raw = raw.select(period.alias("period"), *TYPES)

    # Считаем пустые значения до приведения типов, чтобы отделить их от ошибок разбора.
    metrics = [F.count("*").alias("rows")]
    typed = {}
    for name, dtype in TYPES.items():
        value = F.col(name)
        metrics.append(F.count(F.when(value.isNull(), 1)).alias(f"missing_{name}"))
        if name in FLAGS:
            converted = F.when(value.rlike(r"^[01](\.0+)?$"), F.substring(value, 1, 1).cast("int"))
        else:
            converted = F.expr(f"try_cast(`{name}` as {dtype})")
        typed[name] = converted.alias(name)
        invalid = value.isNotNull() & converted.isNull()
        if name in TIMES:
            # 2400 встречается как обозначение полуночи. Сохраняем отдельно до очистки.
            metrics.append(F.count(F.when(value == "2400", 1)).alias(f"midnight_{name}"))
            invalid = ~value.rlike(CLOCK_PATTERN) & (value != "2400")
        metrics.append(F.count(F.when(invalid, 1)).alias(f"invalid_{name}"))

    wrong_month = F.date_format(typed["FlightDate"], "yyyy-MM") != F.col("period")
    metrics.append(F.count(F.when(wrong_month, 1)).alias("wrong_month"))
    for label in (0, 1):
        metrics.append(F.count(F.when(typed["ArrDel15"] == label, 1)).alias(f"class_{label}"))
    monthly = {row.period: row.asDict() for row in raw.groupBy("period").agg(*metrics).collect()}

    # Сравниваем исходные строки целиком, включая поля за пределами выборки модели.
    lines = spark.read.text(paths).select(period.alias("period"), "value")
    hashes = lines.where(~F.col("value").startswith('"Year",')).select(
        "period", F.sha2("value", 256).alias("digest")
    )
    duplicates = hashes.groupBy("period").agg(
        F.count("*").alias("lines"),
        (F.count("*") - F.countDistinct("digest")).alias("duplicates"),
    )
    for row in duplicates.collect():
        if row.lines != monthly[row.period]["rows"]:
            raise ValueError(f"Число строк CSV и текста расходится: {row.period}")
        monthly[row.period]["duplicates"] = row.duplicates

    results = []
    for record in records:
        stats = monthly[record["period"]]
        if stats["rows"] != record["rows"] or "duplicates" not in stats:
            raise ValueError(f"Проверка полноты не пройдена: {record['period']}")
        results.append(stats)
    totals = {key: sum(row[key] for row in results) for key in results[0] if key != "period"}
    report = {"spark": spark.version, "schema": TYPES, "totals": totals, "months": results}
    (output / "quality.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(totals, flush=True)

    # Небольшой пример для согласования типов с автором признаков.
    sample = raw.filter(F.col("FlightDate") == "2023-01-02").select(*typed.values())
    sample.write.mode("overwrite").parquet(str(output / "schema_sample.parquet"))


def main():
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "pyspark==3.5.5", "jdk4py==17.0.9.2"],
        check=True,
    )
    from jdk4py import JAVA_HOME

    os.environ["JAVA_HOME"] = str(JAVA_HOME)
    from pyspark.sql import SparkSession

    (manifest,) = Path("/kaggle/input").rglob("bts/manifest.json")
    spark = (
        SparkSession.builder.master("local[2]")
        .appName("BTS quality")
        .config("spark.sql.shuffle.partitions", "64")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )
    try:
        profile(spark, manifest, Path("/kaggle/working"))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
