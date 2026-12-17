import json
from pathlib import Path
from runpy import run_path

import pytest

ROOT = Path(__file__).parents[1]
storage = run_path(str(ROOT / "notebooks/storage/store_bts.py"))


@pytest.fixture
def report():
    return json.loads((ROOT / "docs/cleaning.json").read_text(encoding="utf-8"))


def test_expected_counts_match_cleaning(report):
    counts = storage["expected_counts"](report)
    assert counts.total() == 13_708_649
    assert sum(counts[period, 1] for period in {key[0] for key in counts}) == 2_836_664
    assert counts["2023-01", 0] == 410_484
    assert counts["2023-01", 1] == 116_713


def test_missing_month(report):
    report["months"].pop()
    with pytest.raises(ValueError, match="24 месяца"):
        storage["expected_counts"](report)


def test_wrong_monthly_balance_even_if_total_matches(report):
    report["months"][0]["steps"][-1]["remaining"] += 1
    report["months"][1]["steps"][-1]["remaining"] -= 1
    with pytest.raises(ValueError, match="2023-01"):
        storage["expected_counts"](report)


def test_swapped_labels(report):
    for group in report["status_counts"]:
        if group["reason"] == "kept" and group["period"] == "2023-01":
            group["ArrDel15"] = 1 - group["ArrDel15"]
    with pytest.raises(ValueError, match="класса"):
        storage["expected_counts"](report)
