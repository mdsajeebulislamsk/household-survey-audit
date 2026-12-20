# Paste this entire file into ONE notebook cell. No training or target rewriting.
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import pyreadstat
from sklearn.metrics import average_precision_score
from tqdm.auto import tqdm


def finish_analysis(
    study_directory, data_path, followup_directory=None, measurement_only=False
):
    study = Path(study_directory)
    if followup_directory is None:
        candidates = [
            p
            for p in study.glob("reviewer_followup_*")
            if (p / "training_complete.json").exists()
        ]
        if not candidates:
            raise FileNotFoundError("No completed reviewer follow-up directory found.")
        followup = max(
            candidates, key=lambda p: (p / "training_complete.json").stat().st_mtime
        )
    else:
        followup = Path(followup_directory)
    out = followup / "closure_audit"
    out.mkdir(exist_ok=True)
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Update data_path: {data_path}")
    _, meta = pyreadstat.read_dta(str(data_path), metadataonly=True)
    columns = ["hhid", "survey_wave", "loan_D"] + [
        c
        for c in meta.column_names
        if re.fullmatch(
            r"ba_(type|days|income)\d+|loan_(value|from_who|cash|whose)\d+", c
        )
    ]
    if not set(["hhid", "survey_wave", "loan_D"]).issubset(meta.column_names):
        raise ValueError("Required source identifiers or loan gate are absent.")
    data, _ = pyreadstat.read_dta(str(data_path), usecols=columns)
    years = {1: 2007, 2: 2009, 3: 2011, 4: 2014, 5: 2018}
    data["year"] = pd.to_numeric(data.survey_wave, errors="raise").map(years)
    if data.year.isna().any():
        raise ValueError("Unexpected wave codes.")
    pd.DataFrame(
        {
            "column": columns,
            "label": [meta.column_names_to_labels.get(c, "") for c in columns],
        }
    ).to_csv(out / "measurement_source_labels.csv", index=False)

    def numeric(column):
        if column not in data:
            return pd.Series(np.nan, index=data.index)
        return pd.to_numeric(data[column], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )

    def slots(prefix):
        return sorted(
            [c for c in data if re.fullmatch(prefix + r"\d+", c)],
            key=lambda c: int(re.search(r"\d+$", c).group()),
        )

    business = slots("ba_income")
    loans = slots("loan_value")
    if not business or not loans:
        raise ValueError("Missing business or loan amount slots.")
    bvalues = data[business].apply(pd.to_numeric, errors="coerce")
    lvalues = data[loans].apply(pd.to_numeric, errors="coerce")
    bactive_missing = pd.Series(False, index=data.index)
    lactive_missing = bactive_missing.copy()
    slot_audit = []
    for col in business:
        suffix = re.search(r"\d+$", col).group()
        # Occupation fields are strings in this release. Domestic/nonworking categories
        # are reviewed separately; their blank income is not assumed to be nonresponse.
        typ = (
            data.get("ba_type" + suffix, pd.Series("", index=data.index))
            .fillna("")
            .astype(str)
            .str.strip()
        )
        nonwork = typ.isin(
            [
                "Household Chores/housewife",
                "Student",
                "Unable to work / not looking for work / Retired",
                "N/A (children under 5)",
            ]
        )
        listed = typ.ne("") & ~nonwork
        missing = listed & numeric(col).isna()
        bactive_missing |= missing
        slot_audit.append(
            dict(
                column=col,
                listed_slots=int(listed.sum()),
                listed_but_amount_missing=int(missing.sum()),
                amount_observed=int(numeric(col).notna().sum()),
            )
        )
    for col in loans:
        suffix = re.search(r"\d+$", col).group()
        listed = (
            numeric("loan_from_who" + suffix).gt(0)
            | numeric("loan_cash" + suffix).isin([1, 2])
            | numeric("loan_whose" + suffix).isin([1, 2])
        )
        missing = listed & numeric(col).isna()
        lactive_missing |= missing
        slot_audit.append(
            dict(
                column=col,
                listed_slots=int(listed.sum()),
                listed_but_amount_missing=int(missing.sum()),
                amount_observed=int(numeric(col).notna().sum()),
            )
        )
    pd.DataFrame(slot_audit).to_csv(out / "measurement_slot_audit.csv", index=False)
    gate = numeric("loan_D")
    original_business = bvalues.sum(axis=1, min_count=1)
    original_loans = lvalues.sum(axis=1, min_count=1)
    gate_zero = gate.eq(0) & original_loans.isna()
    original_loans = original_loans.mask(gate_zero, 0.0)
    # Flags are not proof of nonresponse. Do not create synthetic zeros.
    flags = pd.DataFrame(
        dict(
            hhid=data.hhid,
            year=data.year,
            business_listed_amount_missing=bactive_missing,
            business_amount_observed=original_business.notna(),
            loan_listed_amount_missing=lactive_missing,
            loan_gate_zero_fill=gate_zero,
            loan_gate_no_but_nonzero_amount=gate.eq(0)
            & lvalues.fillna(0).ne(0).any(axis=1),
            loan_gate_yes_but_all_amounts_missing=gate.eq(1)
            & lvalues.isna().all(axis=1),
            loan_gate_unknown=~gate.isin([0, 1]),
        )
    )
    audit = (
        flags.groupby("year")
        .agg(
            rows=("hhid", "size"),
            business_reported=("business_amount_observed", "sum"),
            business_listed_amount_missing=("business_listed_amount_missing", "sum"),
            loan_listed_amount_missing=("loan_listed_amount_missing", "sum"),
            documented_no_loan_zero_fills=("loan_gate_zero_fill", "sum"),
            no_loan_gate_nonzero_amount=("loan_gate_no_but_nonzero_amount", "sum"),
            yes_loan_gate_all_amounts_missing=(
                "loan_gate_yes_but_all_amounts_missing",
                "sum",
            ),
            loan_gate_unknown=("loan_gate_unknown", "sum"),
        )
        .reset_index()
    )
    audit.to_csv(out / "measurement_audit_by_wave.csv", index=False)
    flags.to_csv(out / "measurement_flags_household.csv.gz", index=False)

    if measurement_only:
        print(audit.to_string(index=False))
        return str(out)

    # Expected selection within boundary ties, independent of household identifiers.
    def tie_aware_precision(actual_event, prediction, fraction=0.2):
        a, p = np.asarray(actual_event, float), np.asarray(prediction, float)
        k = max(1, int(np.ceil(fraction * len(a))))
        cutoff = np.partition(p, k - 1)[k - 1]
        below, tied = p < cutoff, p == cutoff
        remaining = k - int(below.sum())
        expected_hits = a[below].sum() + remaining * a[tied].mean()
        return float(expected_hits / k), (
            float(expected_hits / a.sum()) if a.sum() else np.nan
        )

    prediction_path = followup / "tables/common_support_predictions.csv.gz"
    predictions = pd.read_csv(prediction_path, dtype={"hhid": str, "origin_group": str})
    config = json.loads((followup / "protocol.json").read_text())
    primary_targets = config["targets"]
    final = predictions.loc[predictions.year.eq(2018)].copy()
    lookup = flags.copy()
    lookup["hhid"] = lookup.hhid.map(
        lambda x: (
            str(int(x))
            if isinstance(x, (int, float, np.integer, np.floating))
            and pd.notna(x)
            and float(x).is_integer()
            else str(x).strip()
        )
    )
    flagmap = lookup.set_index(["hhid", "year"])
    sensitivity = []
    for target, flagcol in [
        ("business_income_real2018", "business_listed_amount_missing"),
        ("debt_real2018", "loan_listed_amount_missing"),
    ]:
        part = final.loc[final.target.eq(target)].copy()
        if not len(part):
            continue
        keys = pd.MultiIndex.from_frame(part[["hhid", "year"]])
        available = keys.isin(flagmap.index)
        if not available.all():
            raise ValueError("Prediction/source keys do not match.")
        part["listed_missing_flag"] = flagmap[flagcol].reindex(keys).to_numpy()
        for label, group in [
            ("all_original_support", part),
            ("exclude_flagged_listed_amounts", part.loc[~part.listed_missing_flag]),
        ]:
            for (protocol, model), g in group.groupby(["protocol", "model"]):
                sensitivity.append(
                    dict(
                        protocol=protocol,
                        target=target,
                        model=model,
                        sensitivity=label,
                        households=g.hhid.nunique(),
                        MAE=float((g.actual - g.prediction).abs().mean()),
                        scaled_MAE=float(
                            ((g.actual - g.prediction).abs() / g.scale).mean()
                        ),
                        interpretation="post-hoc scoring sensitivity; no model refit and no target rewriting",
                    )
                )
    pd.DataFrame(sensitivity).to_csv(
        out / "listed_amount_missing_sensitivity.csv", index=False
    )

    panel = pd.read_csv(
        study / "tables/household_states_real2018.csv", dtype={"hhid": str}
    )
    manifest = pd.read_csv(study / "tables/household_split.csv", dtype={"hhid": str})
    fit_ids = set(manifest.loc[manifest.split.isin(["train", "validation"]), "hhid"])
    train_amounts = pd.to_numeric(
        panel.loc[
            panel.hhid.isin(fit_ids) & panel.year.le(2014), "business_income_real2018"
        ],
        errors="coerce",
    ).dropna()
    threshold = float(train_amounts.quantile(0.2))
    ranking = []
    for (protocol, model), group in tqdm(
        list(
            final.loc[final.target.eq("business_income_real2018")].groupby(
                ["protocol", "model"]
            )
        ),
        desc="Correct tie-aware ranking",
    ):
        event = group.actual.to_numpy() <= threshold
        p = group.prediction.to_numpy()
        precision, recall = tie_aware_precision(event, p)
        prevalence = float(event.mean())
        ranking.append(
            dict(
                protocol=protocol,
                model=model,
                households=len(group),
                training_q20=threshold,
                prevalence=prevalence,
                expected_precision_at_20pct=precision,
                expected_recall_at_20pct=recall,
                expected_lift=precision / prevalence if prevalence else np.nan,
                average_precision=(
                    float(average_precision_score(event, -p)) if event.any() else np.nan
                ),
                unique_prediction_values=len(np.unique(p)),
                interpretation="analytic expectation under uniform boundary-tie selection; descriptive proxy",
            )
        )
    ranking = pd.DataFrame(ranking)
    ranking.to_csv(out / "low_income_proxy_ranking_tie_aware.csv", index=False)
    constants = ranking.loc[
        ranking.model.isin(["zero", "training_mean", "training_median"])
    ]
    if len(constants) and not np.allclose(
        constants.expected_precision_at_20pct, constants.prevalence
    ):
        raise AssertionError("Constant predictor tie correction failed.")
    (out / "completion.json").write_text(
        json.dumps(
            dict(
                training_performed=False,
                targets_modified=False,
                measurement_rules="Official S5 earnings roster and S23 respondent/spouse loan gate",
                limitations="Listed-slot missingness remains a flag; external validation not performed.",
                contribution="Comparative evaluation of sparse household-state forecasting; no established new mathematical method",
            ),
            indent=2,
        )
    )
    manuscript = """Contribution

We compare learned household state-transition models with direct multi-horizon, tabular and constant baselines on a five-wave socioeconomic panel. Matched-window supervision audits, outcome-specific errors, seed analyses and clustered bootstrap comparisons assess when recursive attention models provide additional predictive value. The results show protocol-dependent benefits rather than uniform superiority of attention or recursive forecasting.

Measurement

The earnings state aggregates reported annual household earnings from activities listed for the main respondent; it should not be interpreted as a complete total of all household members' business income. The loan state aggregates reported values of loans in the respondent/spouse loan roster. Official survey instruments distinguish the repeated activity and loan rosters and instruct respondents reporting no outstanding loans to skip the loan list. Unused roster slots are not treated as missing earning activities. Listed income-earning activities with unavailable amounts and inconsistent loan gates are flagged; original target values are preserved. The recorded loan values are not assumed to equal a separately verified principal balance.

Limitations

Only one five-wave household panel was analysed, and independent external validation was not conducted. Transferability to other cohorts, locations and survey systems therefore remains untested. Follow-up model comparisons were designed after inspection of the original test results and are exploratory. Clustered bootstrap intervals are conditional on fitted models and do not provide calibrated household prediction intervals. Four-year next-wave transitions exceed the two-to-three-year step sizes observed during final recursive-model training. Residual measurement and nonrandom attrition biases may remain. Low-income ranking is a descriptive proxy and does not establish program eligibility or causal allocation benefits.

Survey sources

https://braclseultrapovertyenvironment.org/data
See the questionnaires linked from the data portal.

Draft status

These paragraphs narrow the claims to the available evidence. Literature positioning and editorial suitability still require assessment; no claim of a new mathematical method or journal acceptance is made.
"""
    (out / "manuscript_scope_measurement_limitations.md").write_text(
        manuscript, encoding="utf-8"
    )
    print("\nMeasurement audit:")
    print(audit.to_string(index=False))
    print("\nCorrected constant-predictor ranking:")
    print(
        constants[
            [
                "protocol",
                "model",
                "prevalence",
                "expected_precision_at_20pct",
                "expected_lift",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )
    print("\nNo training performed; no primary scores or targets overwritten.")
    print("Closure outputs:", out)
    return str(out)


if __name__ == "__main__":
    import sys

    finish_analysis(sys.argv[1], "private/panel.dta")
