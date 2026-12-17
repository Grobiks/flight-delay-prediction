"""Партиционирование очищенных рейсов BTS и проверка результата в Kaggle."""

import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path


def expected_counts(report):
    periods = [f"{year}-{month:02d}" for year in (2023, 2024) for month in range(1, 13)]
    if [month["period"] for month in report["months"]] != periods:
        raise ValueError("Ожидалось 24 месяца в отчёте очистки")

    counts = Counter()
    for group in report["status_counts"]:
        if group["reason"] != "kept":
            continue
        label = group["ArrDel15"]
        if label not in (0, 1) or group["period"] not in periods:
            raise ValueError(f"Неожиданная группа в отчёте очистки: {group}")
        counts[group["period"], label] += group["count"]

    for month in report["months"]:
        period = month["period"]
        total = counts[period, 0] + counts[period, 1]
        if total == 0 or total != month["steps"][-1]["remaining"]:
            raise ValueError(f"Расходится число строк за {period}")
    for label in (0, 1):
        if sum(counts[p, label] for p in periods) != report["classes"][str(label)]:
            raise ValueError(f"Расходится число строк класса {label}")
    if counts.total() != report["kept"]:
        raise ValueError("Расходится итоговое число строк после очистки")
    return counts


def verify_counts(frame, expected):
    from pyspark.sql import functions as F

    groups = frame.groupBy("year", "month", "ArrDel15").agg(
        F.count("*").alias("rows"),
        F.count(
            F.when(
                F.col("FlightDate").isNull()
                | (F.year("FlightDate") != F.col("year"))
                | (F.month("FlightDate") != F.col("month")),
                1,
            )
        ).alias("misplaced"),
    )
    actual = Counter()
    for row in groups.collect():
        if row.misplaced:
            raise ValueError(f"Дата не совпадает с разделом: {row}")
        actual[f"{row.year}-{row.month:02d}", row.ArrDel15] += row.rows
    if actual != expected:
        raise ValueError(f"Недостающие группы: {expected - actual}. Лишние: {actual - expected}")


def inspect_files(root, expected):
    from pyarrow.parquet import ParquetFile

    files = []
    for period in sorted({key[0] for key in expected}):
        year, month = period.split("-")
        directory = root / f"year={year}" / f"month={int(month)}"
        parts = list(directory.glob("*.parquet"))
        if len(parts) != 1:
            raise ValueError(f"{period}: ожидался один файл, найдено {len(parts)}")
        path = parts[0]
        metadata = ParquetFile(path).metadata
        codecs = {
            metadata.row_group(i).column(j).compression
            for i in range(metadata.num_row_groups)
            for j in range(metadata.num_columns)
        }
        if codecs != {"SNAPPY"} or metadata.num_rows != expected[period, 0] + expected[period, 1]:
            raise ValueError(f"Проверка Parquet не пройдена: {path}")
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        files.append(
            {
                "period": period,
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": checksum,
                "rows": metadata.num_rows,
                "delayed": expected[period, 1],
            }
        )
    if len(list(root.rglob("*.parquet"))) != len(files):
        raise ValueError("Вне ожидаемых партиций найдены дополнительные файлы")
    return files


def store(spark, source, output):
    from pyspark.sql import functions as F

    report = json.loads((source / "cleaning.json").read_text(encoding="utf-8"))
    expected = expected_counts(report)
    flights = spark.read.parquet(str(source / "cleaned.parquet"))
    if flights.count() != report["kept"]:
        raise ValueError("Размер исходной таблицы отличается от отчёта очистки")

    root = output / "flights"
    manifest = output / "storage.json"
    manifest.unlink(missing_ok=True)
    by_month = flights.withColumn("year", F.year("FlightDate")).withColumn(
        "month", F.month("FlightDate")
    )
    (
        by_month.repartition(24, "year", "month")
        .write.mode("overwrite")
        .partitionBy("year", "month")
        .option("compression", "snappy")
        .parquet(str(root))
    )
    restored = spark.read.parquet(str(root))
    data = restored.select(*flights.columns)
    if data.dtypes != flights.dtypes or set(restored.columns) != set(by_month.columns):
        raise ValueError("После записи изменилась схема")
    verify_counts(restored, expected)
    files = inspect_files(root, expected)
    # При равном числе строк достаточно одной разности с учётом кратности.
    if flights.exceptAll(data).take(1):
        raise ValueError("После чтения Parquet изменились значения или кратность строк")

    summary = {
        "spark": spark.version,
        "rows": report["kept"],
        "classes": report["classes"],
        "schema": dict(restored.dtypes),
        "compression": "snappy",
        "partitions": len(files),
        "parquet_bytes": sum(item["bytes"] for item in files),
        "row_comparison": "passed",
        "files": files,
    }
    manifest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary["rows"], "rows,", len(files), "files,", summary["parquet_bytes"], "bytes")


def main():
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "pyspark==3.5.5", "jdk4py==17.0.9.2"],
        check=True,
    )
    from jdk4py import JAVA_HOME

    os.environ["JAVA_HOME"] = str(JAVA_HOME)
    from pyspark.sql import SparkSession

    (report,) = Path("/kaggle/input").rglob("cleaning.json")
    spark = (
        SparkSession.builder.master("local[2]")
        .appName("BTS storage")
        .config("spark.sql.shuffle.partitions", "128")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.sources.partitionColumnTypeInference.enabled", "true")
        .getOrCreate()
    )
    try:
        store(spark, report.parent, Path("/kaggle/working"))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
