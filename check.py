"""Reconcile published macro scores from aggregate errors only."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


def read(name):
    with Path("reference", name + ".csv").open() as f:
        return list(csv.DictReader(f))


outcomes = defaultdict(dict)
for r in read("outcome_metrics"):
    key = (r["protocol"], r["model"])
    if r["year"] == "2018" and r["target"] in [
        "business_income_real2018",
        "debt_real2018",
        "savings_real2018",
        "owned_land_value_real2018",
    ]:
        outcomes[key][r["target"]] = float(r["scaled_MAE"])
scores = read("primary_and_forward_macro")
assert len(scores) == len(outcomes) == 48
for r in scores:
    v = outcomes[r["protocol"], r["model"]]
    assert len(v) == 4 and abs(mean(v.values()) - float(r["macro_scaled_MAE"])) < 1e-10
print("Reconciled all 48 model/protocol scores.")

from math import sqrt


def results(name):
    with Path("results", name + ".csv").open() as f:
        return [
            {key: float(value) for key, value in row.items() if key != "rule"}
            for row in csv.DictReader(f)
        ]


raw, floor = results("land")
assert floor["negative_all"] == 0 and raw["n"] == floor["n"] == 1018
assert (
    abs(
        raw["mae"]
        - floor["mae"]
        - raw["mean_shortfall"] * raw["negative_scored"] / raw["n"]
    )
    < 1e-8
)
for row in results("audit"):
    N, K, m = row["pool"], row["pool_cases"], row["audit"]
    assert (
        row["ranked"] + m == 182
        and row["priority_hits"] + K == 100
        and N + row["ranked"] == 909
    )
    exact = sqrt(K * (N - K) * (N - m) / (m * (N - 1)))
    assert abs(row["exact_rmse"] - exact) < 1e-8
    assert abs(row["mean_found"] + row["mean_missed"] - 100) < 1e-8
    assert abs(row["bias"]) < 5 * exact / sqrt(row["draws"])
print("Verified the land adjustment and all four audit designs.")
folds = results("branch_folds")
for year in (2011, 2014, 2018):
    group = [r for r in folds if r["year"] == year]
    assert len(group) == 5 and sum(r["branches"] for r in group) == 40
    count = sum(r["n"] for r in group)
    print(
        year,
        "n",
        count,
        "MAEs",
        {
            k: round(sum(r["n"] * r[k] for r in group) / count, 2)
            for k in ("tabpfn", "ridge", "median", "persistence")
        },
    )
    print(
        "Counts",
        {
            k: round(sum(r[k] for r in group), 2)
            for k in ("cases", "budget", "tab_hits", "ridge_hits", "random_hits")
        },
    )
