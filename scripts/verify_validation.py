import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

reports = Path(__file__).resolve().parents[1] / "reports"
parser = argparse.ArgumentParser()
parser.add_argument("folder", type=Path)
folder = parser.parse_args().folder
for line in (reports / "catboost_artifacts.sha256").read_text().splitlines():
    expected, name = line.split()
    if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected file: {name}")


def metrics(name):
    return json.loads((reports / f"{name}_metrics.json").read_text(encoding="utf-8"))


cb = metrics("catboost")
lr = metrics("baseline")
assert all(cb[k] == lr[k] for k in ("snapshot", "features", "seed"))
best = cb["metrics"]["runs"][cb["metrics"]["best_run"] - 1]
model = CatBoostClassifier().load_model(str(folder / "best.cbm"))
assert model.feature_names_ == cb["features"]
assert model.tree_count_ == best["trees"]
assert [model.feature_names_[i] for i in model.get_cat_feature_indices()] == cb["metrics"][
    "categories"
]


def read(name):
    frame = pd.read_parquet(folder / f"{name}_validation.parquet")
    assert len(frame) == 3403465 and frame.row_id.notna().all()
    return frame.set_index("row_id", verify_integrity=True)


base = read("baseline")
pred = read("catboost").loc[base.index]
y = base.ArrDel15
assert y.isin([0, 1]).all() and y.sum() == 748647
assert pred.ArrDel15.notna().all() and (pred.ArrDel15 == y).all()
for p, ref in [(base.logistic, lr["metrics"]["logistic"]), (pred.catboost, best)]:
    assert p.notna().all() and p.between(0, 1).all()
    ap, auc = average_precision_score(y, p), roc_auc_score(y, p)
    assert abs(ap - ref["average_precision"]) < 1e-10
    assert abs(auc - ref["roc_auc"]) < 1e-10
    print(p.name, len(p), ap, auc)
