"""Проверка чтения общего набора и записи Parquet в Kaggle."""

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def main():
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "pyspark==3.5.5", "jdk4py>=17,<18"],
        check=True,
    )
    from jdk4py import JAVA_HOME, JAVA_VERSION

    os.environ["JAVA_HOME"] = str(JAVA_HOME)
    from pyspark.sql import SparkSession

    (source,) = Path("/kaggle/input").rglob("flights_sample.json")
    output = Path("/kaggle/working")
    spark = SparkSession.builder.master("local[2]").appName("flight-delay-check").getOrCreate()
    try:
        flights = spark.read.option("multiLine", True).json(str(source))
        target = str(output / "sample.parquet")
        flights.write.mode("overwrite").option("compression", "snappy").parquet(target)
        rows = spark.read.parquet(target).groupBy("ArrDel15").count().collect()
        counts = {row.ArrDel15: row["count"] for row in rows}
        if counts != {0: 4, 1: 4}:
            raise ValueError(f"Unexpected class counts: {counts}")
        report = {
            "python": platform.python_version(),
            "java": str(JAVA_VERSION),
            "spark": spark.version,
            "master": spark.sparkContext.master,
            "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "counts": counts,
        }
        (output / "cpu.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(report)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
