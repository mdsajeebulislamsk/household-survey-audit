"""Evaluate endpoint predictions and repeat finite-population audit draws."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import hypergeom, spearmanr

out = Path("results")
out.mkdir(exist_ok=True)
seeds = [11, 29, 47]


def ensemble(target):
    frames = [
        pd.read_csv(f"private/gpu/{target}_real2018_{s}.csv", dtype={"hhid": str})
        .set_index("hhid")
        .sort_index()
        for s in seeds
    ]
    d = frames[0].copy()
    assert len(d) == 1496 and d.index.is_unique
    for v in frames:
        assert d[["actual", "paired"]].equals(v[["actual", "paired"]])
        assert np.isfinite(v.prediction).all()
    d["prediction"] = np.mean([v.prediction for v in frames], axis=0)
    return d


def simulate(events, audit_size, rng, draws=10000):
    ranked = 182 - audit_size
    tail = events[ranked:]
    N = len(tail)
    K = int(tail.sum())
    priority = int(events[:ranked].sum())
    # Conditional simple random sampling, without replacement within each draw.
    h = np.array(
        [tail[rng.choice(N, audit_size, replace=False)].sum() for _ in range(draws)]
    )
    missed = K - h
    estimate = (N / audit_size - 1) * h
    error = estimate - missed
    dist = hypergeom(N, K, audit_size)
    theoretical_sd = N / audit_size * dist.std()
    assert abs(error.mean()) < 5 * theoretical_sd / np.sqrt(draws)
    return dict(
        ranked=ranked,
        audit=audit_size,
        priority_hits=priority,
        pool=N,
        pool_cases=K,
        draws=draws,
        mean_found=priority + h.mean(),
        mean_missed=missed.mean(),
        mean_estimate=estimate.mean(),
        bias=error.mean(),
        mae=abs(error).mean(),
        rmse=np.sqrt(np.mean(error**2)),
        exact_rmse=theoretical_sd,
        p_zero=np.mean(h == 0),
        exact_p_zero=dist.pmf(0),
        within_ten=np.mean(abs(error) <= 10),
        estimate_lo=np.percentile(estimate, 2.5),
        estimate_hi=np.percentile(estimate, 97.5),
    )


def main():
    land = ensemble("owned_land_value")
    d = land[land.paired]
    assert len(d) == 1018 and d.actual.min() >= 0
    rows = []
    for method, x in [
        ("raw", land.prediction),
        ("floor", land.prediction.clip(lower=0)),
    ]:
        y = x[d.index]
        err = y - d.actual
        rows.append(
            dict(
                rule=method,
                n=len(y),
                negative_all=int((x < 0).sum()),
                negative_scored=int((y < 0).sum()),
                mean_shortfall=(-y[y < 0]).mean() if (y < 0).any() else 0,
                mae=err.abs().mean(),
                rmse=np.sqrt(np.mean(err**2)),
                smae=err.abs().mean() / 75002.54423451622,
                spearman=spearmanr(y, d.actual).statistic,
                zeros=int((y == 0).sum()),
            )
        )
    assert rows[1]["mae"] <= rows[0]["mae"]
    print(rows)
    pd.DataFrame(rows).to_csv(out / "land.csv", index=False)
    earnings = ensemble("business_income")
    e = earnings[earnings.paired].sort_values("prediction")
    assert e.prediction.is_unique and len(e) == 909
    threshold = 1067.159056514206  # frozen pre-2018 training quantile
    events = e.actual.to_numpy() <= threshold
    assert events.sum() == 100
    print("MAE", abs(e.actual - e.prediction).mean(), "hits", events[:182].sum())
    rng = np.random.default_rng(20261221)
    results = pd.DataFrame([simulate(events, k, rng) for k in [20, 40, 80, 182]])
    results.to_csv(out / "audit.csv", index=False)
    print(results.to_string(index=False))
    (out / "earnings.json").write_text(
        json.dumps(
            dict(
                n=len(e),
                cases=int(events.sum()),
                threshold=threshold,
                hits=int(events[:182].sum()),
                mae=abs(e.actual - e.prediction).mean(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
