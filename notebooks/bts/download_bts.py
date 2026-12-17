"""Загрузка месячных таблиц BTS в рабочий каталог Kaggle."""

import csv
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

BASE_URL = (
    "https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present"
)
PERIOD = [(year, month) for year in (2023, 2024) for month in range(1, 13)]


def inspect_csv(path: Path, year: int, month: int) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        header = stream.readline()
        columns = next(csv.reader([header.decode("utf-8-sig")]))
        if columns[:3] != ["Year", "Quarter", "Month"] or "ArrDel15" not in columns:
            raise ValueError(f"{path.name}: неверный заголовок BTS")
        digest.update(header)
        # Первые три поля BTS числовые. Остальные могут содержать запятые в кавычках.
        prefix = f"{year},{(month - 1) // 3 + 1},{month},".encode()
        count = 0
        for count, line in enumerate(stream, start=1):
            if not line.startswith(prefix):
                raise ValueError(f"{path.name}: неверный период в строке {count + 1}")
            digest.update(line)
    if not count:
        raise ValueError(f"{path.name}: пустая таблица")
    return {"rows": count, "csv_bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def download(url: str, archive: Path) -> None:
    for attempt in range(3):
        try:
            with urlopen(url, timeout=120) as response, archive.open("wb") as target:
                shutil.copyfileobj(response, target, length=1024 * 1024)
            with ZipFile(archive) as source:
                if len([name for name in source.namelist() if name.lower().endswith(".csv")]) != 1:
                    raise ValueError(f"{url}: ожидался один CSV")
            return
        except (OSError, BadZipFile):
            if attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))


def load_month(root: Path, year: int, month: int) -> dict:
    period = f"{year}-{month:02d}"
    url = f"{BASE_URL}_{year}_{month}.zip"
    target = root / f"flights_{period}.csv"
    metadata = root / f"{period}.json"
    if target.exists() and metadata.exists():
        saved = json.loads(metadata.read_text(encoding="utf-8"))
        with target.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if saved["url"] == url and saved["sha256"] == checksum:
            return saved

    with tempfile.TemporaryDirectory(dir=root) as tmp:
        archive = Path(tmp) / "source.zip"
        staged = Path(tmp) / target.name
        download(url, archive)
        with ZipFile(archive) as source:
            member = next(name for name in source.namelist() if name.lower().endswith(".csv"))
            with source.open(member) as data, staged.open("wb") as output:
                shutil.copyfileobj(data, output, length=1024 * 1024)
        record = {
            "period": period,
            "url": url,
            "file": target.name,
            "zip_bytes": archive.stat().st_size,
            **inspect_csv(staged, year, month),
        }
        staged.replace(target)
        staged_meta = Path(tmp) / metadata.name
        staged_meta.write_text(json.dumps(record, indent=2), encoding="utf-8")
        staged_meta.replace(metadata)
        return record


def main(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.json"
    manifest.unlink(missing_ok=True)
    records = []
    for year, month in PERIOD:
        record = load_month(root, year, month)
        print(record["period"], record["rows"], flush=True)
        records.append(record)

    expected = {f"{year}-{month:02d}" for year, month in PERIOD}
    if {r["period"] for r in records} != expected or len(records) != 24:
        raise ValueError("Ожидалось 24 разных месяца")
    if {p.name for p in root.glob("*.csv")} != {r["file"] for r in records}:
        raise ValueError("Состав каталога отличается от списка выгрузки")
    summary = {key: sum(r[key] for r in records) for key in ("rows", "csv_bytes", "zip_bytes")}
    print(summary)
    result = json.dumps({"totals": summary, "months": records}, indent=2)
    manifest.write_text(result, encoding="utf-8")


if __name__ == "__main__":
    main(Path("/kaggle/working/bts"))
