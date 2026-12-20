"""Rolling-origin, branch-blocked checks of fixed earnings rules."""

import panel as p
import numpy as np
import pandas as pd
from pathlib import Path

p.TABPFN_CHECKPOINT = str(Path("private/model.ckpt").resolve())
target = p.PRIMARY_TARGETS[0]
p.selected = [target]
j = p.FEATURES.index(target)
branch = np.array([p.origin_map[h].split("|")[0] for h in p.HHIDS])
groups = np.random.default_rng(20261221).permutation(np.unique(branch))
rows = []
for k, block in enumerate(np.array_split(groups, 5)):
    test = np.flatnonzero(np.isin(branch, block))
    train = np.flatnonzero(~np.isin(branch, block))
    assert not set(branch[train]) & set(branch[test])
    for o, end in [(2009, 2011), (2011, 2014), (2014, 2018)]:
        windows = p.training_windows(train, o)
        trans = p.StateTransform().fit(train, o)
        testw = p.evaluation_windows(test, o, end)
        model = p.TabularDynamics("ridge", {"alpha": 10}, 11).fit(windows, trans)
        pred = p.forecast(model, testw, trans, "rolling")
        pred = pred.loc[pred.target.eq(target) & pred.paired].copy()
        assert pred.prediction.notna().all()
        tab = p.TabularDynamics("tabpfn_v2", {}, 11).fit(windows, trans)
        tf = p.forecast(tab, testw, trans, "rolling", batch_size=256)
        tf = tf.loc[tf.target.eq(target) & tf.paired].copy()
        assert tf.hhid.equals(pred.hhid) and tf.prediction.notna().all()
        threshold = np.nanquantile(p.VALUES[train][:, p.YEARS <= o, j], 0.2)
        event = tf.actual.to_numpy() <= threshold
        budget = int(np.ceil(0.2 * len(tf)))

        def hits(x):
            cutoff = np.sort(x)[budget - 1]
            return (
                event[x < cutoff].sum()
                + (budget - (x < cutoff).sum()) * event[x == cutoff].mean()
            )

        median = np.nanmedian([p.VALUES[w.hh, w.origin + 1, j] for w in windows])
        row = dict(
            fold=k,
            origin=o,
            year=end,
            n=len(pred),
            branches=len(block),
            budget=budget,
            cases=event.sum(),
            tab_hits=hits(tf.prediction.to_numpy()),
            ridge_hits=hits(pred.prediction.to_numpy()),
            random_hits=budget * event.mean(),
        )
        for name, yhat in [
            ("tabpfn", tf.prediction),
            ("ridge", pred.prediction),
            ("median", median),
            ("persistence", pred.persistence),
        ]:
            row[name] = abs(pred.actual - yhat).mean()
        print(row)
        rows.append(row)
Path("results").mkdir(exist_ok=True)
df = pd.DataFrame(rows)
df.to_csv("results/branch_folds.csv", index=False)
for y, g in df.groupby("year"):
    print(
        y,
        g.n.sum(),
        np.average(
            g[["tabpfn", "ridge", "median", "persistence"]], weights=g.n, axis=0
        ),
    )
