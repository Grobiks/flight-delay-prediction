"""Замеры Spark на одной версии очищенных рейсов BTS."""

import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from statistics import median
from time import perf_counter

REPEATS = 3
MONTH = "2023-01"


def prepare_files(root, work, manifest):
    flat = work / "flat"
    flat.mkdir()
    for item in manifest["files"]:
        path = root / item["path"]
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                raise ValueError(f"Данные отличаются от манифеста: {path}")
        shutil.copyfile(path, flat / f"{item['period']}.parquet")
        target = work / "partitioned" / item["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(flat / f"{item['period']}.parquet", target)
    if len(list(flat.glob("*.parquet"))) != 24:
        raise ValueError("Ожидалось 24 отдельных месяца")


def query(frame):
    from pyspark.sql import functions as F

    return frame.groupBy("Reporting_Airline").agg(
        F.count("*").alias("flights"),
        F.sum("ArrDel15").alias("delayed"),
        F.sum("Distance").alias("miles"),
    )


def measure(spark, cases, expected, output, timings):
    reference = None
    names = list(cases)
    for repeat in range(REPEATS + 1):
        order = names[repeat % len(names) :] + names[: repeat % len(names)]
        for name in order:
            spark.sparkContext.setJobGroup(f"{name}_{repeat}", name)
            start = perf_counter()
            result = query(cases[name])
            rows = result.collect()
            elapsed = perf_counter() - start
            values = sorted(tuple(row) for row in rows)
            totals = sum(row.flights for row in rows), sum(row.delayed for row in rows)
            if totals != expected or (reference is not None and values != reference):
                raise ValueError(f"Расходятся агрегаты {name}: {totals}, ожидалось {expected}")
            reference = values
            if repeat == 0:
                with (output / f"{name}.txt").open("w", encoding="utf-8") as plan:
                    with redirect_stdout(plan):
                        result.explain(mode="formatted")
            else:
                timings.append({"case": name, "repeat": repeat, "seconds": elapsed})
                print(name, repeat, round(elapsed, 3), flush=True)
    return reference


def benchmark(spark, manifest, work, output):
    flat = spark.read.parquet(str(work / "flat"))
    partitioned = spark.read.parquet(str(work / "partitioned"))
    expected = manifest["rows"], manifest["classes"]["1"]
    january = next(item for item in manifest["files"] if item["period"] == MONTH)
    timings = []

    # Общая схема и распределение строк при записи всех форматов.
    source = flat.repartition(24)
    formats = {}
    sizes = {}
    for codec in ("csv", "uncompressed", "snappy", "zstd"):
        folder = work / codec
        if codec == "csv":
            source.write.option("header", True).csv(str(folder))
            formats[codec] = (
                spark.read.schema(flat.schema)
                .option("header", True)
                .option("mode", "FAILFAST")
                .csv(str(folder))
            )
        else:
            source.write.option("compression", codec).parquet(str(folder))
            formats[codec] = spark.read.parquet(str(folder))
        parts = list(folder.glob("part-*"))
        sizes[codec] = {"files": len(parts), "bytes": sum(p.stat().st_size for p in parts)}
    reference = measure(spark, formats, expected, output, timings)

    month_cases = {
        "flat_month": flat.filter("year(FlightDate) = 2023 AND month(FlightDate) = 1"),
        "partitioned_month": partitioned.filter("year = 2023 AND month = 1"),
    }
    measure(spark, month_cases, (january["rows"], january["delayed"]), output, timings)

    projection = formats["snappy"].select("Reporting_Airline", "ArrDel15", "Distance")
    spark.sparkContext.setJobGroup("fill_cache", "fill_cache")
    start = perf_counter()
    cached = projection.cache()
    try:
        count = cached.count()
        fill_seconds = perf_counter() - start
        if count != expected[0]:
            raise ValueError("В кеше изменилось число строк")
        if measure(spark, {"cached": cached}, expected, output, timings) != reference:
            raise ValueError("Результат из кеша отличается от исходного")
    finally:
        cached.unpersist(blocking=True)

    with (output / "timings.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case", "repeat", "seconds"])
        writer.writeheader()
        writer.writerows(timings)
    seconds = {
        name: median(row["seconds"] for row in timings if row["case"] == name)
        for name in [*formats, *month_cases, "cached"]
    }
    return {
        "rows": expected[0],
        "month": MONTH,
        "month_rows": january["rows"],
        "sizes": sizes,
        "repeats": REPEATS,
        "median_seconds": seconds,
        "cache_fill_seconds": fill_seconds,
        "node": {
            "spark": spark.version,
            "python": platform.python_version(),
            "master": spark.sparkContext.master,
            "cpu_visible": os.cpu_count(),
            "machine": platform.machine(),
            "driver_memory": spark.sparkContext.getConf().get("spark.driver.memory"),
            "shuffle_partitions": spark.conf.get("spark.sql.shuffle.partitions"),
        },
    }


def save_dag(events, output):
    stages = {}
    with events.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["Event"] != "SparkListenerJobStart":
                continue
            group = (event.get("Properties") or {}).get("spark.jobGroup.id")
            if group != "partitioned_month_1":
                continue
            for stage in event["Stage Infos"]:
                stages[stage["Stage ID"]] = stage
    if not stages:
        raise ValueError("В журнале Spark отсутствуют стадии запроса за январь")
    lines = ["flowchart LR"]
    for number, stage in sorted(stages.items()):
        tasks = stage["Number of Tasks"]
        lines.append(f'    s{number}["Stage {number} · {tasks} tasks"]')
        for parent in stage["Parent IDs"]:
            lines.append(f"    s{parent} --> s{number}")
    (output / "dag.mmd").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "pyspark==3.5.5", "jdk4py==17.0.9.2"],
        check=True,
    )
    from jdk4py import JAVA_HOME

    os.environ["JAVA_HOME"] = str(JAVA_HOME)
    from pyspark.sql import SparkSession

    (path,) = Path("/kaggle/input").rglob("storage.json")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    output = Path("/kaggle/working")
    with tempfile.TemporaryDirectory(dir=output) as temp:
        work = Path(temp)
        prepare_files(path.parent / "flights", work, manifest)
        events = work / "events"
        events.mkdir()
        spark = (
            SparkSession.builder.master("local[2]")
            .appName("BTS benchmark")
            .config("spark.driver.memory", "4g")
            .config("spark.sql.shuffle.partitions", "8")
            .config("spark.sql.adaptive.enabled", "false")
            .config("spark.eventLog.enabled", "true")
            .config("spark.eventLog.compress", "false")
            .config("spark.eventLog.dir", events.as_uri())
            .getOrCreate()
        )
        try:
            app_id = spark.sparkContext.applicationId
            report = benchmark(spark, manifest, work, output)
        finally:
            spark.stop()
        log = events / app_id
        shutil.copyfile(log, output / "spark-events.jsonl")
        save_dag(log, output)
        report["manifest_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        (output / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
