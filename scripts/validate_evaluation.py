#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--evaluation-dir", required=True)
a = p.parse_args()
e = Path(a.evaluation_dir)
m = json.loads((e / "test_metrics.json").read_text())
d = json.loads((e / "decision.json").read_text())
assert m["n"] == m["tp"] + m["fp"] + m["fn"] + m["tn"]
assert m["threshold"] == d["threshold"] == 0.2
assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (398315, 962375, 303004, 1898088)
for name in ["by_period.csv", "by_Reporting_Airline.csv", "by_OriginAirportID.csv"]:
    df = pd.read_csv(e / name)
    assert (df.threshold.round(8) == 0.2).all(), name
    assert (df.n == df[["tp", "fp", "fn", "tn"]].sum(axis=1)).all(), name
    assert ((df.fp_per_1000 - (1000 * df.fp / df.n)).abs() < 1e-6).all(), name
    assert ((df.fn_per_1000 - (1000 * df.fn / df.n)).abs() < 1e-6).all(), name
    print(name, "OK; groups=", len(df))
print("test matrix OK; FP/1000=", 1000 * m["fp"] / m["n"], "FN/1000=", 1000 * m["fn"] / m["n"])
