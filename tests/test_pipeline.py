import hashlib
import io
import json
import urllib.request
from pathlib import Path
from runpy import run_path
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).parents[1]
build = run_path(str(ROOT / "notebooks/pipeline/build.py"))["build"]
pipeline = run_path(str(ROOT / "notebooks/pipeline/pipeline.py"))
schema = json.loads((ROOT / "docs/quality.json").read_text(encoding="utf-8"))["schema"]


def test_schema_and_nulls():
    missing = dict.fromkeys(schema, 0)
    missing["Flight_Number_Reporting_Airline"] = 1
    pipeline["validate"](schema, schema, missing)
    with pytest.raises(ValueError, match="Схема"):
        pipeline["validate"]({**schema, "Distance": "string"}, schema, missing)
    for key in ["ArrDel15", "CRSDepTime", "Distance"]:
        with pytest.raises(ValueError, match=key):
            pipeline["validate"](schema, schema, {**missing, key: 1})


def test_bundle(tmp_path):
    script = build(tmp_path)
    metadata = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert metadata["code_file"] == script.name
    assert metadata["kernel_sources"] == ["grobikso/flight-delay-team-13-bts"]
    module = run_path(str(script))
    assert len(module["REFERENCE"]["months"]) == 24
    for stage in ("download", "profile", "clean", "store"):
        assert callable(module[f"make_{stage}"]())


def test_repeat_and_failure(tmp_path, monkeypatch):
    module = run_path(str(build(tmp_path / "kernel")))
    output = tmp_path / "output"
    output.mkdir()
    work = tmp_path / "work"
    calls = []

    def fixture_download(url, timeout):
        archive = io.BytesIO()
        calls.append(url)
        _, year, month = url.removesuffix(".zip").rsplit("_", 2)
        quarter = (int(month) - 1) // 3 + 1
        with ZipFile(archive, "w") as source:
            source.writestr(
                "sample.csv",
                f"Year,Quarter,Month,ArrDel15\n{year},{quarter},{month},1\n",
            )

        archive.seek(0)
        return archive

    def profile(spark, manifest, directory):
        assert json.loads(manifest.read_text())["totals"]["rows"] == 24
        report = {"schema": schema, "totals": {"missing_ArrDel15": 0}}
        (directory / "quality.json").write_text(json.dumps(report))

    def clean(spark, manifest, quality, directory):
        assert quality["schema"] == schema
        (directory / "cleaning.json").write_text('{"kept":24}')

    def store(spark, directory, destination):
        report = {"rows": 24, "partitions": 24, "row_comparison": "passed"}
        (destination / "storage.json").write_text(json.dumps(report))

    def execute():
        module["run"](None, work, output, module["make_download"](), profile, clean, store)

    monkeypatch.setitem(module["run"].__globals__, "check_cleaned", lambda *args: {})
    # Подменяем только сеть в загрузчике. Архивы, CSV и манифест настоящие.
    monkeypatch.setattr(urllib.request, "urlopen", fixture_download)
    for _ in range(2):
        execute()
        log = (output / "pipeline.jsonl").read_text().splitlines()
        assert [json.loads(row)["stage"] for row in log] == [
            "download",
            "profile",
            "clean",
            "store",
        ]
        assert len(calls) == 24

    def reject(*args):
        raise ValueError("Пропуски")

    monkeypatch.setitem(module["run"].__globals__, "check_cleaned", reject)
    with pytest.raises(ValueError, match="Пропуски"):
        execute()
    assert not (output / "storage.json").exists()
    last = json.loads((output / "pipeline.jsonl").read_text().splitlines()[-1])
    assert last["stage"] == "clean" and last["status"] == "failed"


def test_reset_uses_only_verified_snapshot(tmp_path, monkeypatch):
    module = run_path(str(build(tmp_path / "kernel")))
    inputs = tmp_path / "input"
    source = inputs / "previous/bts"
    source.mkdir(parents=True)
    reference = module["REFERENCE"]
    for row in reference["months"]:
        payload = row["period"].encode()
        (source / row["file"]).write_bytes(payload)
        row["sha256"] = hashlib.sha256(payload).hexdigest()
    manifest = source / "manifest.json"
    manifest.write_text(json.dumps(reference))
    attempts = []

    def reset(url, timeout):
        attempts.append(url)
        raise ConnectionResetError(104, "Connection reset by peer")

    def profile(spark, path, work):
        assert path == manifest
        raise StopIteration

    def execute():
        module["run"](
            None,
            tmp_path / "work",
            tmp_path,
            module["make_download"](),
            profile,
            None,
            None,
            inputs,
        )

    monkeypatch.setattr(urllib.request, "urlopen", reset)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    with pytest.raises(StopIteration):
        execute()
    assert len(attempts) == 3
    event = json.loads((tmp_path / "pipeline.jsonl").read_text().splitlines()[0])
    assert event["source"] == "kaggle_snapshot"
    assert event["network_error"] == "ConnectionResetError"
    assert event["status"] == "passed"

    (source / reference["months"][-1]["file"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA256"):
        execute()
    manifest.write_text("{}")
    with pytest.raises(ValueError, match="отличается"):
        execute()
