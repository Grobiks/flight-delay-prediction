from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

INPUT_PATH = Path("reports/baseline_validation.parquet")
OUTPUT_DIR = Path("reports")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.5

# Загрузка предсказаний
df = pd.read_parquet(INPUT_PATH)

y_true = df["ArrDel15"].astype(int)
y_proba = df["logistic"]
y_pred = (y_proba >= THRESHOLD).astype(int)

# Матрица ошибок
cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()

print("Baseline Logistic Regression — Confusion Matrix")
print(cm)

print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        target_names=["Без задержки", "Задержка"],
        zero_division=0,
    )
)

print("\nОсновные метрики:")
print(f"Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
print(f"Recall:    {recall_score(y_true, y_pred, zero_division=0):.4f}")
print(f"F1-score:  {f1_score(y_true, y_pred, zero_division=0):.4f}")

print("\nЭлементы матрицы:")
print(f"TN: {tn:,}")
print(f"FP: {fp:,}")
print(f"FN: {fn:,}")
print(f"TP: {tp:,}")

# Визуализация
plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt=",",
    cmap="Blues",
    xticklabels=["Без задержки", "Задержка"],
    yticklabels=["Без задержки", "Задержка"],
)

plt.xlabel("Предсказанный класс")
plt.ylabel("Фактический класс")
plt.title(f"Baseline Logistic Regression — Confusion Matrix (threshold = {THRESHOLD})")

plt.tight_layout()

image_path = OUTPUT_DIR / "confusion_matrix_baseline.png"
plt.savefig(image_path, dpi=300, bbox_inches="tight")
plt.show()

print(f"\nМатрица ошибок сохранена: {image_path}")
