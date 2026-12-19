#!/usr/bin/env python3
"""Memory-bounded aggregation from prepared train/validation/test Parquet files."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

GROUPS = {
    "month": ["year", "month"],
    "carrier": ["Reporting_Airline"],
    "origin_airport": ["OriginAirportID"],
    "destination_airport": ["DestAirportID"],
    "route": ["route"],
    "departure_hour": ["departure_hour"],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prepared-dir", required=True)
    p.add_argument("--output-dir", default="dashboard/data")
    p.add_argument("--batch-size", type=int, default=500_000)
    a = p.parse_args()
    root = Path(a.prepared_dir)
    files = sorted(root.glob("**/*.parquet"))
    if not files:
        raise SystemExit(f"No parquet files under {root}")
    cols = [
        "FlightDate",
        "ArrDel15",
        "Reporting_Airline",
        "OriginAirportID",
        "DestAirportID",
        "route",
        "departure_hour",
    ]
    totals = defaultdict(lambda: [0, 0])
    groups = {name: defaultdict(lambda: [0, 0]) for name in GROUPS}
    min_date = max_date = None
    for path in files:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=a.batch_size, columns=cols):
            df = batch.to_pandas()
            df["FlightDate"] = pd.to_datetime(df.FlightDate, errors="coerce")
            df = df.dropna(subset=["FlightDate", "ArrDel15"])
            df = df[df.ArrDel15.isin([0, 1])].copy()
            if df.empty:
                continue
            lo, hi = df.FlightDate.min(), df.FlightDate.max()
            min_date = lo if min_date is None or lo < min_date else min_date
            max_date = hi if max_date is None or hi > max_date else max_date
            df["year"] = df.FlightDate.dt.year
            df["month"] = df.FlightDate.dt.month
            totals["all"][0] += len(df)
            totals["all"][1] += int(df.ArrDel15.sum())
            for name, keys in GROUPS.items():
                agg = df.groupby(keys, dropna=False).ArrDel15.agg(["size", "sum"]).reset_index()
                for row in agg.itertuples(index=False, name=None):
                    key = tuple(str(x) for x in row[:-2])
                    groups[name][key][0] += int(row[-2])
                    groups[name][key][1] += int(row[-1])
        print(f"processed: {path}")
    n, delayed = totals["all"]
    result = {
        "period": {"start": str(min_date.date()), "end": str(max_date.date())},
        "n": n,
        "delayed": delayed,
        "delay_rate": delayed / n if n else None,
        "groups": {},
    }
    for name, keys in GROUPS.items():
        records = []
        for key, (count, delay) in groups[name].items():
            rec = dict(zip(keys, key, strict=True))
            rec.update(
                n=count,
                delayed=delay,
                delay_rate=delay / count if count else None,
                delay_rate_pct=100 * delay / count if count else None,
            )
            records.append(rec)
        result["groups"][name] = sorted(
            records, key=lambda r: (r.get("year", ""), r.get("month", 0), -r["n"])
        )
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "full_flight_aggregates.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {k: result[k] for k in ["period", "n", "delayed", "delay_rate"]},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
