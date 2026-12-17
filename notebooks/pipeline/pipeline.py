"""Полный цикл обработки рейсов BTS на одном узле Kaggle."""

import hashlib
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from datetime import UTC, datetime
from http.client import IncompleteRead
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.error import URLError

REFERENCE = None  # При сборке подставляем манифест из docs.


@contextmanager
def stage(log, name):
    start = perf_counter()
    event = {"stage": name, "started": datetime.now(UTC).isoformat(), "status": "failed"}
    print(name, "started", flush=True)
    try:
        yield event
        event["status"] = "passed"
    except Exception as error:
        event["error"] = type(error).__name__
        raise
    finally:
        event["seconds"] = round(perf_counter() - start, 3)
        line = json.dumps(event)
        print(line, flush=True)
        with log.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")


def validate(schema, expected, missing):
    if schema != expected:
        raise ValueError("Схема очищенных рейсов отличается от схемы BTS")
    # Номер рейса используется в проверке повторов и может отсутствовать.
    required = expected.keys() - {"Flight_Number_Reporting_Airline"}
    if absent := {key: missing[key] for key in sorted(required) if missing[key]}:
        raise ValueError(f"Пропуски после очистки: {absent}")


def check_cleaned(spark, work, schema):
    from pyspark.sql import functions as F

    frame = spark.read.parquet(str(work / "cleaned.parquet"))
    missing = (
        frame.agg(*[F.count(F.when(F.col(key).isNull(), 1)).alias(key) for key in schema])
        .first()
        .asDict()
    )
    validate(dict(frame.dtypes), schema, missing)
    return missing


def read_report(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified_snapshot(inputs, reference):
    candidates = list(inputs.rglob("bts/manifest.json"))
    if len(candidates) != 1:
        raise ValueError(f"Ожидалась одна выгрузка BTS в Kaggle Input, найдено {len(candidates)}")
    manifest = candidates[0]
    if reference is None or read_report(manifest) != reference:
        raise ValueError("Выгрузка Kaggle отличается от docs/bts-manifest.json")
    for row in reference["months"]:
        path = manifest.parent / row["file"]
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if checksum != row["sha256"]:
            raise ValueError(f"Не совпадает SHA256: {path.name}")
    return manifest


def run(spark, work, output, download, profile, clean, store, inputs=Path("/kaggle/input")):
    log = output / "pipeline.jsonl"
    log.write_text("", encoding="utf-8")
    (output / "storage.json").unlink(missing_ok=True)
    manifest = work / "bts/manifest.json"
    with stage(log, "download") as event:
        event["source"] = "bts"
        try:
            download(manifest.parent)
        except (ConnectionError, TimeoutError, URLError, IncompleteRead) as error:
            event["network_error"] = type(error).__name__
            event["source"] = "kaggle_snapshot"
            print("BTS unavailable, verifying Kaggle snapshot", flush=True)
            manifest = verified_snapshot(inputs, REFERENCE)
        event.update(read_report(manifest)["totals"])
        (output / "manifest.json").write_bytes(manifest.read_bytes())
    with stage(log, "profile") as event:
        profile(spark, manifest, work)
        quality = read_report(work / "quality.json")
        event["missing_labels"] = quality["totals"]["missing_ArrDel15"]
        (output / "quality.json").write_bytes((work / "quality.json").read_bytes())
    with stage(log, "clean") as event:
        clean(spark, manifest, quality, work)
        event["missing"] = check_cleaned(spark, work, quality["schema"])
        event["kept"] = read_report(work / "cleaning.json")["kept"]
        (output / "cleaning.json").write_bytes((work / "cleaning.json").read_bytes())
    with stage(log, "store") as event:
        store(spark, work, output)
        report = read_report(output / "storage.json")
        event.update({k: report[k] for k in ("rows", "partitions", "row_comparison")})


def main(download, profile, clean, store):
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "pyspark==3.5.5", "jdk4py==17.0.9.2"],
        check=True,
    )
    from jdk4py import JAVA_HOME

    os.environ["JAVA_HOME"] = str(JAVA_HOME)
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.master("local[2]")
        .appName("BTS pipeline")
        .config("spark.sql.shuffle.partitions", "128")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.sources.partitionColumnTypeInference.enabled", "true")
        .getOrCreate()
    )
    output = Path("/kaggle/working")
    try:
        with TemporaryDirectory(dir=output) as temp:
            run(spark, Path(temp), output, download, profile, clean, store)
    finally:
        spark.stop()
