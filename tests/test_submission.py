import csv
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "evaluation"


def load_json(file):
    return json.loads(file.read_text(encoding="utf-8"))


def test_threshold_locked_before_test():
    decision = load_json(REPORTS / "decision.json")
    with (REPORTS / "thresholds.csv").open(encoding="utf-8") as file:
        rows = [r for r in csv.DictReader(file) if r["model"] == decision["model"]]
    assert len(rows) == 19
    winner = max(rows, key=lambda r: (float(r["f1"]), float(r["threshold"])))
    assert float(winner["threshold"]) == decision["threshold"] == 0.20
    assert (
        decision["sha256"] == (REPORTS.parent / "catboost_artifacts.sha256").read_text().split()[0]
    )


@pytest.mark.parametrize("key", ["period", "Reporting_Airline", "OriginAirportID", "DestAirportID"])
def test_dashboard_confusion_counts(key):
    reference = load_json(REPORTS / "test_metrics.json")
    with (REPORTS / f"by_{key}.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len({r[key] for r in rows}) == len(rows)
    for name in ("n", "tn", "fn", "fp", "tp"):
        assert sum(int(r[name]) for r in rows) == reference[name]
    for r in rows:
        n = int(r["n"])
        assert n == sum(int(r[k]) for k in ("tn", "fn", "fp", "tp"))
        for k in ("fp", "fn"):
            assert float(r[k + "_per_1000"]) == pytest.approx(1000 * int(r[k]) / n)


def test_full_statistics():
    full = load_json(ROOT / "reports/dashboard/data/full_flight_aggregates.json")
    assert len(full["groups"]["month"]) == 24
    for rows in full["groups"].values():
        assert sum(row["n"] for row in rows) == full["n"] == 13708649
        assert sum(row["delayed"] for row in rows) == full["delayed"] == 2836664
