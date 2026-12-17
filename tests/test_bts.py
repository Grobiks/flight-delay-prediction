import json
from pathlib import Path
from runpy import run_path
from zipfile import ZipFile

import pytest

bts = run_path(str(Path(__file__).parents[1] / "notebooks/bts/download_bts.py"))


def test_full_period_and_resume(tmp_path, monkeypatch):
    requests = []

    def fixture_download(url, archive):
        requests.append(url)
        _, year, month = url.removesuffix(".zip").rsplit("_", 2)
        quarter = (int(month) - 1) // 3 + 1
        with ZipFile(archive, "w") as source:
            source.writestr(
                "sample.csv",
                f"Year,Quarter,Month,ArrDel15\n{year},{quarter},{month},1\n",
            )

    monkeypatch.setitem(bts["load_month"].__globals__, "download", fixture_download)
    bts["main"](tmp_path)
    bts["main"](tmp_path)
    result = json.loads((tmp_path / "manifest.json").read_text())
    assert len(requests) == len(list(tmp_path.glob("*.csv"))) == 24
    assert result["totals"]["rows"] == 24
    assert [row["period"] for row in result["months"]] == [
        f"{year}-{month:02d}" for year in (2023, 2024) for month in range(1, 13)
    ]
    (tmp_path / "flights_2023-01.csv").write_bytes(b"partial")
    bts["main"](tmp_path)
    assert requests[24:] == requests[:1]


def test_wrong_month(tmp_path):
    path = tmp_path / "test.csv"
    path.write_bytes(b"Year,Quarter,Month,ArrDel15\n2023,1,2,1\n")
    with pytest.raises(ValueError, match="неверный период"):
        bts["inspect_csv"](path, 2023, 1)
