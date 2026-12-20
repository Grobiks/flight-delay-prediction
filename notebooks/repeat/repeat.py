import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

OUT = Path("/kaggle/working")


def prepare():
    import hashlib
    import json
    import os
    import subprocess
    import sys
    import time
    from dataclasses import asdict
    from pathlib import Path
    from uuid import uuid4

    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "pyspark==3.5.5", "jdk4py==17.0.9.2"],
        check=True,
    )
    from jdk4py import JAVA_HOME

    os.environ["JAVA_HOME"] = str(JAVA_HOME)
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    pkg = Path("/kaggle/working/local_src/flight_delay")
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("")
    sys.path.insert(0, str(pkg.parent))
    (pkg / "columns.py").write_text(
        (
            '"""Общие поля для подготовки выборок и обучения."""\n\nTARGET = '
            '"ArrDel15"\n\nSCHEDULE_COLUMNS = (\n    "FlightDate",\n    "DayOfW'
            'eek",\n    "Reporting_Airline",\n    "OriginAirportID",\n    "Des'
            'tAirportID",\n    "CRSDepTime",\n    "CRSArrTime",\n    "CRSElaps'
            'edTime",\n    "Distance",\n)\n'
        ),
        encoding="utf8",
    )
    (pkg / "features.py").write_text(
        (
            '"""Feature engineering for BTS flight delay prediction."""\n\nfr'
            "om __future__ import annotations\n\nfrom pyspark.sql import Data"
            "Frame\nfrom pyspark.sql import functions as F\n\nfrom flight_dela"
            "y.columns import SCHEDULE_COLUMNS, TARGET\n\n# Признаки, которые"
            " должны поступать на вход обеих моделей.\nFEATURE_COLUMNS = (\n "
            '   "departure_hour",\n    "month",\n    "day_of_week",\n    "is_w'
            'eekend",\n    "season",\n    "route",\n    "Reporting_Airline",\n '
            '   "OriginAirportID",\n    "DestAirportID",\n    "Distance",\n   '
            ' "CRSElapsedTime",\n)\n\n# Временные и служебные поля, которые не'
            'льзя передавать модели.\nEXCLUDED_FROM_FEATURES = (\n    "Flight'
            'Date",\n    TARGET,\n    "Cancelled",\n    "Diverted",\n    "Fligh'
            't_Number_Reporting_Airline",\n    "CRSArrTime",\n)\n\n\ndef transfo'
            'rm_features(df: DataFrame) -> DataFrame:\n    """Build model fe'
            "atures and target from cleaned BTS flight records.\n\n    The fu"
            "nction does not fit category encoders or calculate statistics."
            "\n    It is safe to apply before a time-based split. Any learne"
            "d encoders\n    must be fitted later on the training partition "
            "only.\n\n    Args:\n        df: Cleaned Spark DataFrame.\n\n    Ret"
            "urns:\n        A single table with features, FlightDate, and ta"
            'rget, preserving\n        row-level correspondence.\n    """\n   '
            " required_columns = set(SCHEDULE_COLUMNS) | {TARGET}\n\n    miss"
            "ing_columns = required_columns - set(df.columns)\n    if missin"
            'g_columns:\n        raise ValueError(f"Missing required columns'
            ': {sorted(missing_columns)}")\n\n    # Плановое местное время вы'
            "лета.\n    # Значение 2400 соответствует полуночи.\n    dep_time"
            ' = F.trim(F.col("CRSDepTime"))\n\n    valid_time = dep_time.rlik'
            'e(r"^([01]\\d|2[0-3])[0-5]\\d$") | (dep_time == "2400")\n\n    dep'
            'arture_hour = (\n        F.when(dep_time == "2400", F.lit(0))\n '
            '       .when(valid_time, F.substring(dep_time, 1, 2).cast("int'
            '"))\n        .otherwise(F.lit(None).cast("int"))\n    )\n\n    # Д'
            "ата используется только для вычисления календарных признаков\n "
            "   # и не включается в итоговую матрицу X.\n    flight_date = F"
            '.to_date("FlightDate")\n\n    month = F.month(flight_date)\n\n    '
            "# Приводим нумерацию Spark (Sunday=1) к BTS (Monday=1).\n    sp"
            "ark_day_of_week = F.dayofweek(flight_date)\n\n    day_of_week = "
            '(((spark_day_of_week + 5) % 7) + 1).cast("int")\n\n    is_weeken'
            "d = F.when(day_of_week.isin(6, 7), 1).otherwise(0)\n\n    season"
            ' = (\n        F.when(month.isin(12, 1, 2), "winter")\n        .w'
            'hen(month.isin(3, 4, 5), "spring")\n        .when(month.isin(6,'
            ' 7, 8), "summer")\n        .when(month.isin(9, 10, 11), "autumn'
            '")\n        .otherwise(None)\n    )\n\n    # Маршрут направленный:'
            " A -> B и B -> A различаются.\n    route = F.concat_ws(\n       "
            ' "->",\n        F.coalesce(F.col("OriginAirportID").cast("strin'
            'g"), F.lit("__UNKNOWN__")),\n        F.coalesce(F.col("DestAirp'
            'ortID").cast("string"), F.lit("__UNKNOWN__")),\n    )\n\n    prep'
            'ared = df.select(\n        departure_hour.alias("departure_hour'
            '"),\n        month.alias("month"),\n        day_of_week.alias("d'
            'ay_of_week"),\n        is_weekend.alias("is_weekend"),\n        '
            'season.alias("season"),\n        route.alias("route"),\n        '
            'F.coalesce(\n            F.col("Reporting_Airline").cast("strin'
            'g"),\n            F.lit("__UNKNOWN__"),\n        ).alias("Report'
            'ing_Airline"),\n        F.coalesce(\n            F.col("OriginAi'
            'rportID").cast("string"),\n            F.lit("__UNKNOWN__"),\n  '
            '      ).alias("OriginAirportID"),\n        F.coalesce(\n        '
            '    F.col("DestAirportID").cast("string"),\n            F.lit("'
            '__UNKNOWN__"),\n        ).alias("DestAirportID"),\n        F.col'
            '("Distance").cast("double").alias("Distance"),\n        F.col("'
            'CRSElapsedTime").cast("double").alias("CRSElapsedTime"),\n     '
            '   F.to_date("FlightDate").alias("FlightDate"),\n        F.col('
            'TARGET).cast("int").alias(TARGET),\n    )\n    return prepared\n'
        ),
        encoding="utf8",
    )
    (pkg / "splitting.py").write_text(
        (
            '"""Deterministic date-based dataset splitting and split diagno'
            'stics."""\n\nfrom __future__ import annotations\n\nfrom dataclasse'
            "s import dataclass\n\nfrom pyspark.sql import DataFrame\nfrom pys"
            "park.sql import functions as F\n\nfrom flight_delay.columns impo"
            "rt TARGET\n\n\n@dataclass(frozen=True)\nclass TimeSplit:\n    train"
            ": DataFrame\n    validation: DataFrame\n    test: DataFrame\n    "
            "rejected: DataFrame\n\n\n@dataclass(frozen=True)\nclass SplitStati"
            "stics:\n    split: str\n    min_date: object\n    max_date: objec"
            "t\n    total_flights: int\n    delayed_flights: int\n    on_time_"
            "flights: int\n    delay_rate: float | None\n\n\ndef split_by_time("
            'df: DataFrame) -> TimeSplit:\n    """Split records into fixed d'
            'ate ranges; retain unassignable rows with reasons."""\n    if "'
            'FlightDate" not in df.columns:\n        raise ValueError("Missi'
            'ng required column: FlightDate")\n\n    original = F.col("Flight'
            'Date")\n\n    # Preserve the original value before normalizing F'
            'lightDate.\n    source_column = "__split_source_flight_date"\n  '
            "  while source_column in df.columns:\n        source_column += "
            '"_"\n\n    staged = df.withColumn(source_column, original)\n    s'
            'ource = F.col(source_column)\n\n    as_string = source.cast("str'
            'ing")\n    parsed = F.to_date(source)\n\n    normalized = staged.'
            'withColumn("FlightDate", parsed)\n\n    missing = source.isNull('
            ') | (F.trim(as_string) == "")\n\n    reason = (\n        F.when(m'
            'issing, "missing_date")\n        .when(parsed.isNull(), "invali'
            'd_date")\n        .when(\n            (parsed < F.lit("2023-01-0'
            '1").cast("date"))\n            | (parsed >= F.lit("2025-01-01")'
            '.cast("date")),\n            "out_of_period",\n        )\n    )\n\n'
            '    rejected = (\n        normalized.withColumn("source_flight_'
            'date", source)\n        .withColumn("rejection_reason", reason)'
            '\n        .filter(F.col("rejection_reason").isNotNull())\n      '
            "  .drop(source_column)\n    )\n\n    # Remove the temporary colum"
            "n from all regular splits.\n    normalized = normalized.drop(so"
            "urce_column)\n\n    def select(start: str, end: str) -> DataFram"
            'e:\n        return normalized.filter(\n            (F.col("Fligh'
            'tDate") >= F.lit(start).cast("date"))\n            & (F.col("Fl'
            'ightDate") < F.lit(end).cast("date"))\n        )\n\n    return Ti'
            'meSplit(\n        train=select("2023-01-01", "2024-01-01"),\n   '
            '     validation=select("2024-01-01", "2024-07-01"),\n        te'
            'st=select("2024-07-01", "2025-01-01"),\n        rejected=reject'
            "ed,\n    )\n\n\ndef calculate_split_statistics(df: DataFrame, spli"
            't_name: str) -> SplitStatistics:\n    """Calculate date and bin'
            'ary-target statistics, rejecting invalid labels."""\n    requir'
            'ed = {"FlightDate", TARGET}\n    missing = required - set(df.co'
            'lumns)\n    if missing:\n        raise ValueError(f"Missing requ'
            'ired columns: {sorted(missing)}")\n\n    label = F.col(TARGET).c'
            'ast("int")\n    invalid = df.filter(label.isNull() | ~label.isi'
            "n(0, 1)).limit(1).count()\n    if invalid:\n        raise ValueE"
            'rror(f"{TARGET} must contain only non-null binary values 0 and'
            ' 1")\n\n    row = df.agg(\n        F.min(F.to_date("FlightDate"))'
            '.alias("min_date"),\n        F.max(F.to_date("FlightDate")).ali'
            'as("max_date"),\n        F.count(F.lit(1)).alias("total"),\n    '
            '    F.sum(F.when(label == 1, 1).otherwise(0)).alias("delayed")'
            ',\n        F.sum(F.when(label == 0, 1).otherwise(0)).alias("on_'
            'time"),\n    ).first()\n    total = row.total\n    delayed = row.'
            "delayed or 0\n    on_time = row.on_time or 0\n    return SplitSt"
            "atistics(\n        split=split_name,\n        min_date=row.min_d"
            "ate,\n        max_date=row.max_date,\n        total_flights=tota"
            "l,\n        delayed_flights=delayed,\n        on_time_flights=on"
            "_time,\n        delay_rate=delayed / total if total else None,\n"
            "    )\n"
        ),
        encoding="utf8",
    )
    EXPECTED_HASHES = {
        "2023-01": "baa01be4fef50936e10ab660c7dd51b228d79b0c4cd9a9675851192575e68d6b",
        "2023-02": "4f8af1feb97a382e1e6318311ef3fac939298d7baacbb71b8ea33898688a94ad",
        "2023-03": "d77071a1f29e958a56db9b579fc65e2e3bb49cf5d90e8fe5e48acd85ac04c6f1",
        "2023-04": "935a3e0bb454671fe843c071d08873c06b3ab18dfb2f084716ef754d603ef07a",
        "2023-05": "2581ae21a61732c764c021f702665e373e16b9253b861eb3ebab8935d8a775e1",
        "2023-06": "b314fd9099b18c41683fe157f56ae4790a78b262cb2b01f66a788405b33d75c3",
        "2023-07": "34f9ae5ad7a378c86dd8d53b785f4840ba2235168ae735eb3a46f56d370151f5",
        "2023-08": "e1721d304297845466c97b492303df316a1d3709264e66843c7e8c0c590981e5",
        "2023-09": "7e96e43ea246c1403e2388486590eca046427309a3c1087e5a9fd6318b80b84f",
        "2023-10": "cf63ba55d9238cfb250432be16b117ee70b7552e24954ce288e413bcd1af27f4",
        "2023-11": "969ba3e17f6c5b76caccbabb680f1c2b044f0cf8f0d6036f6e71125a0dc7c3e6",
        "2023-12": "85907e1b4a4488df0308c1e8aee91ca1938a62faf1ead2e18b42af9504e1ec75",
        "2024-01": "a91a0673bfd3012e356ae7c4b19cce5a8d9c28100fc8d73458a93ec29686d985",
        "2024-02": "199ff5718e5be8ad5a9e4ecac78ed995f7f00bf1f58ff100d53a84b3b3c5d562",
        "2024-03": "709ca01974cf95946801f013c8ff910f6fb0b88c167ca15fb09bcc1f2e493994",
        "2024-04": "8393d806ede6472a74a3d1eba392010b760c1b2580d742d4cf9eb5dd182b9898",
        "2024-05": "c6f6e6929a306587f8b221d3b7fbf5f555dd4d8a065185dee1b8183dda088577",
        "2024-06": "362ace6dcbc2395cf9f875ee9d452e7df2f58669fa64d727caff4093dcf0cfe4",
        "2024-07": "ca1c048c7744d4265b267df477909d6701f9296984fafb573ed0b86e37a51d3e",
        "2024-08": "a58b231d6a4fa69f1842ed8bbaa15f92cb2a0196682da0f196e51f4066135b1a",
        "2024-09": "80d369e55391c86511c477ac862b063598f9eed6a124ec66cef94487d48b44d6",
        "2024-10": "b884696930609bf13839b02e99041ecebced72e60f2d9e75c10853428edeeb2a",
        "2024-11": "5958c65c7c7c92a4b5e08ed1855d796c54430280074425b1df3210ea8e7018b7",
        "2024-12": "600efe393fb6cbd0423936242a3eb5073c243751a237685b1543c36c4396168d",
    }
    from flight_delay.features import FEATURE_COLUMNS, transform_features
    from flight_delay.splitting import calculate_split_statistics, split_by_time

    inputs = Path("/kaggle/input")
    output = Path("/kaggle/working/team13")
    output.mkdir(exist_ok=True)
    (output / "split_manifest.json").unlink(missing_ok=True)
    (manifest,) = inputs.rglob("storage.json")
    source = json.loads(manifest.read_text())
    assert len(source["files"]) == 24
    assert {r["period"]: r["sha256"] for r in source["files"]} == EXPECTED_HASHES
    paths = []
    for r in source["files"]:
        file = manifest.parent / "flights" / r["path"]
        with file.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == r["sha256"], file
        paths.append(str(file))
    print("Проверены все 24 файла версии 1")
    expected = {
        "train": (6743402, 1386698),
        "validation": (3403465, 748647),
        "test": (3561782, 701319),
    }
    spark = (
        SparkSession.builder.master("local[2]")
        .appName("Team13 split")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "64")
        .getOrCreate()
    )
    start = time.perf_counter()
    try:
        raw = spark.read.parquet(*paths)
        prepared = transform_features(raw).withColumn("row_id", F.monotonically_increasing_id())
        root = output / "prepared"
        prepared.write.mode("overwrite").option("compression", "snappy").parquet(str(root))
        fixed = spark.read.parquet(str(root))
        assert fixed.select("row_id").distinct().count() == 13708649
        parts = split_by_time(fixed)
        assert parts.rejected.count() == 0
        stats = {}
        for name, counts in expected.items():
            part = getattr(parts, name)
            rec = calculate_split_statistics(part, name)
            assert (rec.total_flights, rec.delayed_flights) == counts, rec
            stats[name] = asdict(rec)
            print(name, rec)
            part.write.mode("overwrite").option("compression", "snappy").parquet(str(output / name))
        info = dict(
            snapshot=uuid4().hex,
            version=1,
            features=list(FEATURE_COLUMNS),
            stats=stats,
            spark=spark.version,
            elapsed_s=time.perf_counter() - start,
            source_commit="e2d3a4c6775adc946a9c136a94e600a449aa5433",
        )
        (output / "split_manifest.json").write_text(json.dumps(info, default=str, indent=2))
        print("Снимок", info["snapshot"])
    finally:
        spark.stop()


def baseline():
    import gc
    import json
    import platform
    import time
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import sklearn
    from sklearn.metrics import average_precision_score, roc_auc_score

    inputs = Path("/kaggle/working")
    out = Path("/kaggle/working")
    manifest = inputs / "team13" / "split_manifest.json"
    info = json.loads(manifest.read_text())
    root = manifest.parent
    cols = info["features"]
    cats = ["season", "route", "Reporting_Airline", "OriginAirportID", "DestAirportID"]
    nums = [c for c in cols if c not in cats]
    assert len(set(cols)) == 11 and not {"FlightDate", "row_id", "ArrDel15"}.intersection(cols)
    seed = 42
    target = "ArrDel15"
    versions = dict(
        python=platform.python_version(),
        sklearn=sklearn.__version__,
        pandas=pd.__version__,
        numpy=np.__version__,
    )
    print(info["snapshot"], versions)

    def read_part(name):
        assert name in ("train", "validation")
        frame = pd.read_parquet(root / name, columns=["row_id", target, *cols], engine="pyarrow")
        record = info["stats"][name]
        assert (
            len(frame) == record["total_flights"]
            and frame[target].sum() == record["delayed_flights"]
        )
        assert frame["row_id"].is_unique and frame[target].isin([0, 1]).all()
        for c in cats:
            frame[c] = frame[c].fillna("__UNKNOWN__").astype("category")
        for c in nums:
            frame[c] = frame[c].astype("float32")
            assert np.isfinite(frame[c]).all(), c
        print(name, len(frame), round(frame.memory_usage(deep=True).sum() / 1e6, 1), "MB")
        return frame

    def scores(y, prob):
        assert np.isfinite(prob).all() and (prob >= 0).all() and (prob <= 1).all()
        return dict(
            average_precision=float(average_precision_score(y, prob)),
            roc_auc=float(roc_auc_score(y, prob)),
        )

    def save_result(name, metrics, predictions):
        result = dict(
            snapshot=info["snapshot"], features=cols, seed=seed, versions=versions, metrics=metrics
        )
        predictions.to_parquet(out / f"{name}_validation.parquet", index=False)
        (out / f"{name}_metrics.json").write_text(json.dumps(result, indent=2, default=str))
        print(json.dumps(result, indent=2, default=str))

    train = read_part("train")
    val = read_part("validation")
    pred = val[["row_id", target]].copy()
    gc.collect()

    import joblib
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    start = time.perf_counter()
    prior = float(train[target].mean())
    pred["constant"] = prior
    constant_time = time.perf_counter() - start
    constant = scores(val[target], pred["constant"])
    constant.update(train_rate=prior, fit_predict_s=constant_time, device="CPU")
    assert np.isclose(constant["roc_auc"], 0.5)
    assert np.isclose(constant["average_precision"], val[target].mean())
    print(constant)

    prep = ColumnTransformer(
        [
            ("cats", OneHotEncoder(handle_unknown="ignore", sparse_output=True), cats),
            ("nums", StandardScaler(), nums),
        ],
        sparse_threshold=1.0,
    )
    model = Pipeline(
        [
            ("prep", prep),
            ("lr", LogisticRegression(max_iter=300, solver="lbfgs", random_state=seed)),
        ]
    )
    start = time.perf_counter()
    model.fit(train[cols], train[target])
    fit_s = time.perf_counter() - start
    print("Итерации", model["lr"].n_iter_, "Время", fit_s)
    assert model["lr"].n_iter_[0] < model["lr"].max_iter, "Проверь сходимость и увеличь max_iter"
    assert list(model.classes_) == [0, 1]
    del train
    gc.collect()
    pred["logistic"] = model.predict_proba(val[cols])[:, 1]
    lr = scores(val[target], pred["logistic"])
    lr.update(fit_s=fit_s, device="CPU", params=model["lr"].get_params())
    unknown = val[cols].iloc[:1].copy()
    unknown["route"] = "999999->999998"
    assert np.isfinite(model.predict_proba(unknown)).all()
    path = out / "baseline.joblib"
    joblib.dump(model, path)
    restored = joblib.load(path)
    np.testing.assert_allclose(
        restored.predict_proba(val[cols].iloc[:100])[:, 1], pred["logistic"].iloc[:100], atol=1e-8
    )
    save_result("baseline", {"constant": constant, "logistic": lr}, pred)


def boost():
    import gc
    import json
    import platform
    import time
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import sklearn
    from sklearn.metrics import average_precision_score, roc_auc_score

    inputs = Path("/kaggle/working")
    out = Path("/kaggle/working")
    manifest = inputs / "team13" / "split_manifest.json"
    info = json.loads(manifest.read_text())
    root = manifest.parent
    cols = info["features"]
    cats = ["season", "route", "Reporting_Airline", "OriginAirportID", "DestAirportID"]
    nums = [c for c in cols if c not in cats]
    assert len(set(cols)) == 11 and not {"FlightDate", "row_id", "ArrDel15"}.intersection(cols)
    seed = 42
    target = "ArrDel15"
    versions = dict(
        python=platform.python_version(),
        sklearn=sklearn.__version__,
        pandas=pd.__version__,
        numpy=np.__version__,
    )
    print(info["snapshot"], versions)

    def read_part(name):
        assert name in ("train", "validation")
        frame = pd.read_parquet(root / name, columns=["row_id", target, *cols], engine="pyarrow")
        record = info["stats"][name]
        assert (
            len(frame) == record["total_flights"]
            and frame[target].sum() == record["delayed_flights"]
        )
        assert frame["row_id"].is_unique and frame[target].isin([0, 1]).all()
        for c in cats:
            frame[c] = frame[c].fillna("__UNKNOWN__").astype("category")
        for c in nums:
            frame[c] = frame[c].astype("float32")
            assert np.isfinite(frame[c]).all(), c
        print(name, len(frame), round(frame.memory_usage(deep=True).sum() / 1e6, 1), "MB")
        return frame

    def scores(y, prob):
        assert np.isfinite(prob).all() and (prob >= 0).all() and (prob <= 1).all()
        return dict(
            average_precision=float(average_precision_score(y, prob)),
            roc_auc=float(roc_auc_score(y, prob)),
        )

    def save_result(name, metrics, predictions):
        result = dict(
            snapshot=info["snapshot"], features=cols, seed=seed, versions=versions, metrics=metrics
        )
        predictions.to_parquet(out / f"{name}_validation.parquet", index=False)
        (out / f"{name}_metrics.json").write_text(json.dumps(result, indent=2, default=str))
        print(json.dumps(result, indent=2, default=str))

    train = read_part("train")
    val = read_part("validation")
    pred = val[["row_id", target]].copy()
    gc.collect()

    import catboost
    from catboost import CatBoostClassifier, Pool
    from catboost.utils import get_gpu_device_count

    versions["catboost"] = catboost.__version__
    gpu_count = get_gpu_device_count()
    print("GPU", gpu_count)
    assert gpu_count > 0, "Включи GPU в настройках Kaggle и перезапусти ноутбук"
    base_file = inputs / "baseline_metrics.json"
    base = json.loads(base_file.read_text())
    assert base["snapshot"] == info["snapshot"] and base["features"] == cols
    assert base["versions"]["sklearn"] == sklearn.__version__
    other = pd.read_parquet(base_file.parent / "baseline_validation.parquet")
    assert len(other) == len(pred) and other["row_id"].is_unique
    other = other.set_index("row_id").loc[pred["row_id"]]
    np.testing.assert_array_equal(other[target].to_numpy(), pred[target].to_numpy())
    for key in ("constant", "logistic"):
        print(key, scores(pred[target], other[key].to_numpy()))
    del other

    train_pool = Pool(train[cols], label=train[target], cat_features=cats)
    val_pool = Pool(val[cols], label=val[target], cat_features=cats)
    probe = val[cols].iloc[:100].copy()
    del train, val
    gc.collect()
    runs = []
    path = out / "best.cbm"
    for depth, rate in [(6, 0.10), (8, 0.07), (7, 0.05)]:
        params = dict(
            iterations=350,
            depth=depth,
            learning_rate=rate,
            task_type="GPU",
            devices="0",
            random_seed=seed,
            loss_function="Logloss",
            verbose=50,
            allow_writing_files=False,
        )
        model = CatBoostClassifier(**params)
        start = time.perf_counter()
        model.fit(train_pool, eval_set=val_pool, use_best_model=True, early_stopping_rounds=40)
        elapsed = time.perf_counter() - start
        assert list(model.classes_) == [0, 1]
        prob = model.predict_proba(val_pool)[:, 1]
        rec = scores(pred[target], prob)
        rec.update(params=params, trees=model.tree_count_, fit_s=elapsed)
        runs.append(rec)
        print(rec)
        if len(runs) == 2:
            best_run = len(runs)
            model.save_model(str(path))
            pred["catboost"] = prob
        del model, prob
        gc.collect()

    restored = CatBoostClassifier()
    restored.load_model(str(path))
    np.testing.assert_allclose(
        restored.predict_proba(probe)[:, 1], pred["catboost"].iloc[:100], rtol=1e-6, atol=1e-7
    )
    save_result(
        "catboost", dict(runs=runs, best_run=best_run, device="GPU:0", categories=cats), pred
    )


def evaluate():
    import numpy as np
    import pandas as pd
    from catboost import CatBoostClassifier
    from sklearn.metrics import (
        average_precision_score,
        confusion_matrix,
        precision_recall_fscore_support,
        roc_auc_score,
    )

    manifest = json.loads((OUT / "team13/split_manifest.json").read_text())
    cb = json.loads((OUT / "catboost_metrics.json").read_text())
    assert cb["snapshot"] == manifest["snapshot"] and cb["metrics"]["best_run"] == 2
    record = cb["metrics"]["runs"][1]
    assert record["params"]["depth"] == 8 and record["params"]["learning_rate"] == 0.07
    model = CatBoostClassifier().load_model(str(OUT / "best.cbm"))
    cols = manifest["features"]
    assert cols == model.feature_names_ and model.tree_count_ == record["trees"]
    df = pd.read_parquet(OUT / "team13/test")
    y = df.ArrDel15.to_numpy()
    assert len(df) == 3561782 and df.row_id.is_unique and y.sum() == 701319
    assert pd.to_datetime(df.FlightDate).between("2024-07-01", "2024-12-31").all()
    for c in cols:
        if c in cb["metrics"]["categories"]:
            df[c] = df[c].fillna("__UNKNOWN__").astype("category")
        else:
            df[c] = df[c].astype("float32")
    p = model.predict_proba(df[cols])[:, 1]
    assert np.isfinite(p).all()
    sample = df[cols].iloc[:1]
    single = float(model.predict_proba(sample)[0, 1])
    np.testing.assert_allclose(single, p[0], rtol=1e-6, atol=1e-7)
    t = 0.20
    pred = p >= t
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0
    )
    scores = dict(
        ap=float(average_precision_score(y, p)),
        roc_auc=float(roc_auc_score(y, p)),
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
    )
    reference = {
        "ap": 0.3324490298396886,
        "roc_auc": 0.6630521967887111,
        "n": 3561782,
        "threshold": 0.2,
        "tp": 398315,
        "fp": 962375,
        "fn": 303004,
        "tn": 1898088,
        "precision": 0.29273015896346705,
        "recall": 0.5679512461518937,
        "f1": 0.3863368200623761,
        "fp_per_1000": 270.1948069814492,
        "fn_per_1000": 85.07089990347528,
    }
    result = dict(
        snapshot=manifest["snapshot"],
        threshold=t,
        trees=model.tree_count_,
        fit_s=record["fit_s"],
        validation_ap=record["average_precision"],
        scores=scores,
        delta={k: v - reference[k] for k, v in scores.items()},
        matrix=confusion_matrix(y, pred).tolist(),
        example=json.loads(sample.to_json(orient="records"))[0],
        probability=single,
    )
    (OUT / "repeat.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    stages = [prepare, baseline, boost, evaluate]
    if len(sys.argv) == 3 and sys.argv[1] == "--stage":
        next(f for f in stages if f.__name__ == sys.argv[2])()
    else:
        with (OUT / "repeat.jsonl").open("x") as log:
            for fn in stages:
                start = time.monotonic()
                event = {
                    "stage": fn.__name__,
                    "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                try:
                    subprocess.run([sys.executable, __file__, "--stage", fn.__name__], check=True)
                    event["status"] = "ok"
                except Exception:
                    event.update(status="error", error=traceback.format_exc())
                    raise
                finally:
                    event["seconds"] = round(time.monotonic() - start, 3)
                    print(json.dumps(event), file=log, flush=True)
