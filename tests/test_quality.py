import json
import re
from pathlib import Path
from runpy import run_path

import pytest

from flight_delay.columns import SCHEDULE_COLUMNS, TARGET

ROOT = Path(__file__).parents[1]
quality = run_path(str(ROOT / "notebooks/quality/profile_bts.py"))


def test_model_inputs_and_time_formats():
    assert set(SCHEDULE_COLUMNS) | {TARGET} <= quality["TYPES"].keys()
    assert quality["TYPES"][TARGET] == "int"
    pattern = re.compile(quality["CLOCK_PATTERN"])
    assert all(pattern.fullmatch(t) for t in ["0000", "0800", "2359"])
    assert not any(pattern.fullmatch(t) for t in ["2400", "1260", "800", ""])


def test_monthly_schema_validation(tmp_path):
    source = json.loads((ROOT / "docs/bts-manifest.json").read_text(encoding="utf-8"))
    header = ",".join(quality["TYPES"]) + ",\n"
    for row in source["months"]:
        path = tmp_path / row["file"]
        row["csv_bytes"] = path.write_bytes(header.encode())
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(source), encoding="utf-8")
    _, paths, fields = quality["check_sources"](manifest)
    assert len(paths) == 24
    assert fields[-1] == "_trailing"

    path.write_bytes(header.replace("Distance", "BadField").encode())
    with pytest.raises(ValueError, match="схема"):
        quality["check_sources"](manifest)
