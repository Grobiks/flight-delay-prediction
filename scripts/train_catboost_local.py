from __future__ import annotations

import argparse
import gc
import json
import platform
import time
from pathlib import Path
from typing import Any

import catboost
import numpy as np
import pandas as pd
import sklearn
from catboost import CatBoostClassifier, Pool
from catboost.utils import get_gpu_device_count
from sklearn.metrics import average_precision_score, roc_auc_score

SEED = 42
TARGET = "ArrDel15"
CATEGORICAL_FEATURES = [
    "season",
    "route",
    "Reporting_Airline",
    "OriginAirportID",
    "DestAirportID",
]
EXPECTED_SNAPSHOT = "d91765bb93b549f995978e53ff8e05b0"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the three CatBoost baseline configurations locally."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/prepared"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/catboost_local"))
    parser.add_argument("--task-type", choices=("GPU", "CPU"), default="GPU")
    parser.add_argument("--devices", default="0")
    parser.add_argument("--allow-snapshot-mismatch", action="store_true")
    return parser.parse_args()


def read_split(
    data_dir: Path,
    split: str,
    features: list[str],
    cats: list[str],
    manifest: dict[str, Any],
) -> pd.DataFrame:
    folder = data_dir / split
    if not folder.is_dir():
        raise FileNotFoundError(f"Split directory does not exist: {folder}")

    files = sorted(folder.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet files found in {folder}")

    frame = pd.read_parquet(
        files,
        columns=["row_id", TARGET, *features],
        engine="pyarrow",
    )

    stats = manifest["stats"][split]
    if len(frame) != stats["total_flights"]:
        expected_rows = stats["total_flights"]
        actual_rows = len(frame)
        raise AssertionError(
            f"{split}: expected {expected_rows:,} rows, got {actual_rows:,}"
        )

    if int(frame[TARGET].sum()) != stats["delayed_flights"]:
        raise AssertionError(
            f"{split}: delayed-flight count does not match split_manifest.json"
        )

    if not frame["row_id"].is_unique:
        raise AssertionError(f"{split}: row_id is not unique")

    if not frame[TARGET].isin([0, 1]).all():
        raise AssertionError(f"{split}: {TARGET} contains values outside 0/1")

    numeric = [column for column in features if column not in cats]

    for column in cats:
        frame[column] = frame[column].fillna("__UNKNOWN__").astype("category")

    for column in numeric:
        frame[column] = frame[column].astype("float32")
        if not np.isfinite(frame[column].to_numpy()).all():
            raise AssertionError(f"{split}: non-finite values in {column}")

    memory_mb = frame.memory_usage(deep=True).sum() / 1_000_000
    print(f"{split}: {len(frame):,} rows, {memory_mb:.1f} MB", flush=True)

    return frame


def calculate_scores(
    y: np.ndarray,
    probability: np.ndarray,
) -> dict[str, float]:
    if (
        not np.isfinite(probability).all()
        or (probability < 0).any()
        or (probability > 1).any()
    ):
        raise AssertionError("Predictions contain invalid probabilities")

    return {
        "average_precision": float(average_precision_score(y, probability)),
        "roc_auc": float(roc_auc_score(y, probability)),
    }


def check_baseline(
    data_dir: Path,
    manifest: dict[str, Any],
    features: list[str],
    prediction: pd.DataFrame,
) -> None:
    candidates = [
        data_dir.parent.parent / "reports" / "baseline_metrics.json",
        data_dir / "baseline_metrics.json",
    ]

    baseline_path = next(
        (path for path in candidates if path.is_file()),
        None,
    )

    if baseline_path is None:
        print(
            "WARNING: baseline_metrics.json not found; "
            "skipping baseline metadata check.",
            flush=True,
        )
        return

    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))

    if baseline["snapshot"] != manifest["snapshot"] or baseline["features"] != features:
        raise AssertionError("Baseline snapshot/features do not match prepared data")

    print(
        f"Baseline metadata check: OK ({baseline_path})",
        flush=True,
    )

    pred_path = baseline_path.parent / "baseline_validation.parquet"

    if not pred_path.is_file():
        print(
            "NOTE: baseline_validation.parquet absent; "
            "row_id/label cross-check skipped.",
            flush=True,
        )
        return

    other = pd.read_parquet(
        pred_path,
        engine="pyarrow",
    )

    if len(other) != len(prediction) or not other["row_id"].is_unique:
        raise AssertionError(
            "Baseline validation predictions have unexpected row count/row_id"
        )

    other = other.set_index("row_id").loc[prediction["row_id"]]

    np.testing.assert_array_equal(
        other[TARGET].to_numpy(),
        prediction[TARGET].to_numpy(),
    )

    print(
        "Baseline row_id and target alignment: OK",
        flush=True,
    )


def main() -> None:
    args = parse_args()

    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = data_dir / "split_manifest.json"

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing split manifest: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    snapshot = manifest["snapshot"]

    if snapshot != EXPECTED_SNAPSHOT and not args.allow_snapshot_mismatch:
        raise AssertionError(
            f"Unexpected snapshot {snapshot}; expected {EXPECTED_SNAPSHOT}"
        )

    features = manifest["features"]

    if len(features) != 11 or {
        "FlightDate",
        "row_id",
        TARGET,
    }.intersection(features):
        raise AssertionError("Unexpected feature contract in split_manifest.json")

    if not set(CATEGORICAL_FEATURES).issubset(features):
        raise AssertionError("Categorical features are missing")

    versions = {
        "python": platform.python_version(),
        "catboost": catboost.__version__,
        "sklearn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }

    print(f"Snapshot: {snapshot}", flush=True)
    print(f"Versions: {json.dumps(versions)}", flush=True)
    print(
        f"Device requested: {args.task_type}; devices={args.devices}",
        flush=True,
    )

    if args.task_type == "GPU":
        gpu_count = get_gpu_device_count()

        print(
            f"CatBoost detected GPU count: {gpu_count}",
            flush=True,
        )

        if gpu_count < 1:
            raise RuntimeError(
                "CatBoost cannot detect CUDA GPU. Check driver/CatBoost "
                "or use --task-type CPU."
            )

    train = read_split(
        data_dir,
        "train",
        features,
        CATEGORICAL_FEATURES,
        manifest,
    )

    validation = read_split(
        data_dir,
        "validation",
        features,
        CATEGORICAL_FEATURES,
        manifest,
    )

    prediction = validation[["row_id", TARGET]].copy()

    check_baseline(
        data_dir,
        manifest,
        features,
        prediction,
    )

    print("Building CatBoost Pools...", flush=True)

    train_pool = Pool(
        train[features],
        label=train[TARGET],
        cat_features=CATEGORICAL_FEATURES,
    )

    validation_pool = Pool(
        validation[features],
        label=validation[TARGET],
        cat_features=CATEGORICAL_FEATURES,
    )

    probe = validation[features].iloc[:100].copy()

    del train, validation
    gc.collect()

    runs: list[dict[str, Any]] = []
    best_ap, best_run = -1.0, 0

    model_path = output_dir / "best.cbm"

    configurations = [
        (6, 0.10),
        (8, 0.07),
        (7, 0.05),
    ]

    for run_number, (depth, learning_rate) in enumerate(
        configurations,
        start=1,
    ):
        params = {
            "iterations": 350,
            "depth": depth,
            "learning_rate": learning_rate,
            "task_type": args.task_type,
            "random_seed": SEED,
            "loss_function": "Logloss",
            "verbose": 50,
            "allow_writing_files": False,
        }

        if args.task_type == "GPU":
            params["devices"] = args.devices

        print(
            f"\nRun {run_number}/3: depth={depth}, " f"learning_rate={learning_rate}",
            flush=True,
        )

        model = CatBoostClassifier(**params)

        started = time.perf_counter()

        model.fit(
            train_pool,
            eval_set=validation_pool,
            use_best_model=True,
            early_stopping_rounds=40,
        )

        elapsed = time.perf_counter() - started

        if list(model.classes_) != [0, 1]:
            raise AssertionError(f"Unexpected model classes: {model.classes_}")

        probabilities = model.predict_proba(validation_pool)[:, 1]

        record = calculate_scores(
            prediction[TARGET].to_numpy(),
            probabilities,
        )

        record.update(
            run=run_number,
            params=params,
            trees=int(model.tree_count_),
            fit_s=float(elapsed),
        )

        runs.append(record)

        print(
            json.dumps(record, ensure_ascii=False, indent=2),
            flush=True,
        )

        if record["average_precision"] > best_ap:
            best_ap = record["average_precision"]
            best_run = run_number

            model.save_model(str(model_path))
            prediction["catboost"] = probabilities

        del model, probabilities
        gc.collect()

    print("Checking saved model...", flush=True)

    restored = CatBoostClassifier()
    restored.load_model(str(model_path))

    np.testing.assert_allclose(
        restored.predict_proba(probe)[:, 1],
        prediction["catboost"].iloc[:100].to_numpy(),
        rtol=1e-6,
        atol=1e-7,
    )

    prediction_path = output_dir / "catboost_validation.parquet"
    metrics_path = output_dir / "catboost_metrics.json"

    prediction.to_parquet(
        prediction_path,
        index=False,
    )

    result = {
        "snapshot": snapshot,
        "features": features,
        "seed": SEED,
        "device": args.task_type,
        "devices": (args.devices if args.task_type == "GPU" else None),
        "best_run": best_run,
        "runs": runs,
        "versions": versions,
        "artifacts": {
            "model": model_path.name,
            "validation_predictions": prediction_path.name,
        },
        "model_reload_check": "passed",
    }

    metrics_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    (output_dir / "training_summary.txt").write_text(
        f"snapshot={snapshot}\ndevice={args.task_type}\nbest_run={best_run}\n"
        f"best_average_precision={best_ap:.10f}\nmodel_reload_check=passed\n",
        encoding="utf-8",
    )

    print("\nTRAINING COMPLETE", flush=True)

    print(
        json.dumps(result, ensure_ascii=False, indent=2),
        flush=True,
    )

    print(
        f"Artifacts: {output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
