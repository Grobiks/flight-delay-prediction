"""Проверка обучения CatBoost на GPU в Kaggle."""

import hashlib
import json
import platform
from pathlib import Path

import catboost
from catboost.utils import get_gpu_device_count


def main():
    devices = get_gpu_device_count()
    if devices < 1:
        raise RuntimeError("В этой сессии Kaggle нет доступного GPU")

    (source,) = Path("/kaggle/input").rglob("flights_sample.json")
    rows = json.loads(source.read_text(encoding="utf-8"))
    features = [[row["Distance"], row["CRSDepTime"]] for row in rows]
    labels = [row["ArrDel15"] for row in rows]
    model = catboost.CatBoostClassifier(
        iterations=3,
        depth=2,
        task_type="GPU",
        devices="0",
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(features, labels)
    predictions = model.predict_proba(features)
    if predictions.shape != (8, 2):
        raise ValueError(f"Unexpected prediction shape: {predictions.shape}")
    report = {
        "python": platform.python_version(),
        "catboost": catboost.__version__,
        "gpu_count": devices,
        "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "predictions": len(predictions),
    }
    Path("/kaggle/working/gpu.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
