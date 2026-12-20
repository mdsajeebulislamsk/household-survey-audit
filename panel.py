from __future__ import annotations
import copy, gzip, hashlib, importlib.metadata, json, math, os, random, re, sys, time, traceback, urllib.request
from pathlib import Path
from dataclasses import dataclass
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    average_precision_score,
)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

DATA_PATH = Path(os.environ.get("PANEL", "private/panel.dta"))
OUTPUT_ROOT = Path("private/run")
RUN_MODE = "full"  # 'full', 'quick', or 'synthetic'
SEEDS = [11, 29, 47]
SPLIT_SEED = 20261016
MAX_TRAIN_WINDOWS = 6000  # Identical window budget for every learned family
MAX_EPOCHS = 100
PATIENCE = 12
BATCH_SIZE = 256
N_BOOTSTRAP = 2000
CPU_THREADS = min(10, os.cpu_count() or 1)
TRY_PRETRAINED = True
TABPFN_COMMIT = "4972a65a1b30806315c6f92499959ffbfc69a673"
TABPFN_ESTIMATORS = 2
SYNTHETIC_HOUSEHOLDS = 180
YEARS = np.array([2007, 2009, 2011, 2014, 2018], dtype=int)
TRAIN_CUTOFF = 2011
VALIDATION_END = 2014
FINAL_TRAIN_CUTOFF = 2014
FINAL_TEST_YEAR = 2018
PRIMARY_TARGETS = [
    "business_income_real2018",
    "savings_real2018",
    "debt_real2018",
    "owned_land_value_real2018",
]
ANALYST_ALREADY_VIEWED_2018 = True
USE_GATE_ZEROS = (
    True  # Only documented binary 0 indicators; never fill all missing values with zero
)


def stable_json(x):
    return json.dumps(x, sort_keys=True, indent=2, default=str, allow_nan=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def setup_run():
    global SEEDS, MAX_TRAIN_WINDOWS, MAX_EPOCHS, PATIENCE, BATCH_SIZE, N_BOOTSTRAP, TRY_PRETRAINED
    if RUN_MODE != "full":
        SEEDS = [11]
        MAX_TRAIN_WINDOWS = 200 if RUN_MODE == "synthetic" else 1200
        MAX_EPOCHS = 3 if RUN_MODE == "synthetic" else 12
        PATIENCE = 2 if RUN_MODE == "synthetic" else 4
        BATCH_SIZE = 64
        N_BOOTSTRAP = 100 if RUN_MODE == "synthetic" else 400
        if RUN_MODE == "synthetic":
            TRY_PRETRAINED = False
    if len(SEEDS) != len(set(SEEDS)):
        raise ValueError("SEEDS must contain distinct random seeds.")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    spec = dict(
        run_mode=RUN_MODE,
        seeds=SEEDS,
        split_seed=SPLIT_SEED,
        max_train_windows=MAX_TRAIN_WINDOWS,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
        batch_size=BATCH_SIZE,
        bootstrap=N_BOOTSTRAP,
        cpu_threads=CPU_THREADS,
        primary_targets=PRIMARY_TARGETS,
        use_gate_zeros=USE_GATE_ZEROS,
        pretrained=TRY_PRETRAINED,
        tabpfn_estimators=TABPFN_ESTIMATORS,
        tabpfn_commit=TABPFN_COMMIT,
        training_cutoff=TRAIN_CUTOFF,
        validation_end=VALIDATION_END,
        final_train_cutoff=FINAL_TRAIN_CUTOFF,
        test_year=FINAL_TEST_YEAR,
        historical_test_inspection=ANALYST_ALREADY_VIEWED_2018,
        grouping="branch_spot_original_household",
        protocol_version="1.2.0",
        dataset=str(DATA_PATH),
    )
    run_id = hashlib.sha256(stable_json(spec).encode()).hexdigest()[:12]
    out = OUTPUT_ROOT / f"{RUN_MODE}_{run_id}"
    for sub in ["tables", "figures", "checkpoints", "logs", "cache"]:
        (out / sub).mkdir(parents=True, exist_ok=True)
    (out / "protocol.json").write_text(stable_json(spec), encoding="utf-8")
    versions = {
        p: importlib.metadata.version(p)
        for p in ["numpy", "pandas", "scikit-learn", "torch", "matplotlib", "scipy"]
    }

    for pkg in ["pyreadstat", "huggingface_hub", "tabpfn"]:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"
    versions.update(
        python=sys.version, device="cuda" if torch.cuda.is_available() else "cpu"
    )
    (out / "environment.json").write_text(stable_json(versions), encoding="utf-8")
    torch.set_num_threads(CPU_THREADS)
    print("Run directory:", out, "| Device:", versions["device"], "| Mode:", RUN_MODE)
    return out


OUT = setup_run()
THREAD_LIMITER = threadpool_limits(limits=CPU_THREADS)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
STATUS = []


def log_status(stage, model, status, detail="", **extra):
    STATUS.append(
        dict(stage=stage, model=model, status=status, detail=str(detail), **extra)
    )
    pd.DataFrame(STATUS).to_csv(OUT / "logs" / "model_status.csv", index=False)
    print(f"[{stage}] {model}: {status} {str(detail)[:180]}", flush=True)


def write_prediction_csv(frame, path):
    temporary = Path(str(path) + ".partial")
    with gzip.open(temporary, "wt", encoding="utf-8", newline="") as handle:
        frame.to_csv(handle, index=False)
    # Confirm a complete compressed stream before declaring a prediction artifact complete.
    with gzip.open(temporary, "rb") as handle:
        while handle.read(1024 * 1024):
            pass
    os.replace(temporary, path)


def load_cpi():
    cache = Path(__file__).with_name("cpi.csv")
    if cache.exists():
        cpi = pd.read_csv(cache)
    else:
        url = "https://api.worldbank.org/v2/country/BGD/indicator/FP.CPI.TOTL?date=2007:2018&format=json&per_page=100"
        try:
            with urllib.request.urlopen(url, timeout=45) as response:
                payload = json.load(response)
            cpi = pd.DataFrame(
                [
                    {"year": int(r["date"]), "cpi": r["value"]}
                    for r in payload[1]
                    if r["value"] is not None
                ]
            )
        except Exception as exc:
            raise RuntimeError(
                "CPI download failed. Restore internet or place a CSV with year,cpi columns at "
                + str(cache)
            ) from exc
        cpi.sort_values("year").to_csv(cache, index=False)
    cpi["year"] = pd.to_numeric(cpi["year"], errors="raise").astype(int)
    cpi["cpi"] = pd.to_numeric(cpi["cpi"], errors="raise")
    if cpi["year"].duplicated().any() or (cpi["cpi"] <= 0).any():
        raise ValueError("Invalid CPI cache.")
    lookup = cpi.set_index("year")["cpi"].to_dict()
    if not set(YEARS).issubset(lookup):
        raise ValueError("CPI cache omits a survey year.")
    cpi.to_csv(OUT / "tables" / "cpi_used.csv", index=False)
    return lookup


def canonical_id(value):
    if pd.isna(value):
        return None
    if (
        isinstance(value, (float, np.floating, int, np.integer))
        and float(value).is_integer()
    ):
        return str(int(value))
    return str(value).strip()


def synthetic_panel():
    rng = np.random.default_rng(71)
    features = [
        "business_income_real2018",
        "livestock_income_real2018",
        "poultry_income_real2018",
        "savings_real2018",
        "debt_real2018",
        "owned_land_value_real2018",
        "food_calories_household",
    ]
    scales = np.array([20000, 6000, 800, 2000, 15000, 70000, 18000.0])
    rows = []
    for i in range(SYNTHETIC_HOUSEHOLDS):
        state = np.maximum(0.1, rng.lognormal(0, 0.3, 7)) * scales
        selected = float(i % 2)
        for k, year in enumerate(YEARS):
            if k:
                state = np.maximum(
                    0, state + 0.04 * scales + rng.normal(0, 0.10, 7) * scales
                )
                state[3] += 0.02 * state[0]
            if k and rng.random() < 0.08:
                continue
            values = state.copy()
            values[rng.random(7) < 0.05] = np.nan
            if k < 2:
                values[1:3] = np.nan
            if year == 2018:
                values[6] = np.nan
            rows.append(
                dict(
                    hhid=f"S{i:05d}",
                    year=year,
                    branchid=i % 12,
                    spotno=i % 40,
                    selection_status=selected,
                    **dict(zip(features, values)),
                )
            )
    panel = pd.DataFrame(rows)
    audit = pd.DataFrame(
        [
            dict(
                feature=f,
                source_columns="synthetic",
                definition="Synthetic test variable",
                partial_component_rows=0,
            )
            for f in features
        ]
    )
    return panel, features, audit


def read_panel():
    if RUN_MODE == "synthetic":
        return synthetic_panel()
    import pyreadstat

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Update DATA_PATH. Dataset not found: {DATA_PATH}")
    _, meta = pyreadstat.read_dta(str(DATA_PATH), metadataonly=True)
    names = meta.column_names
    specs = {
        "business_income_real2018": [
            c for c in names if re.fullmatch(r"ba_income\d+", c, re.I)
        ],
        "livestock_income_real2018": [
            c for c in names if re.fullmatch(r"lvst_val\d+", c, re.I)
        ],
        "poultry_income_real2018": [
            c for c in names if re.fullmatch(r"poul_val\d+", c, re.I)
        ],
        "savings_real2018": [
            c
            for c in ["save_home", "save_bank", "save_brac", "save_NGO", "save_guard"]
            if c in names
        ],
        "debt_real2018": [c for c in names if re.fullmatch(r"loan_value\d+", c, re.I)],
        # Inheritance is an acquisition/flow report, not an additional owned-land category.
        "owned_land_value_real2018": [
            c
            for c in [
                "land_own_cult_value",
                "land_own_pond_value",
                "land_own_mort_value",
                "land_own_rent_value",
                "land_own_share_value",
                "land_own_other_value",
            ]
            if c in names
        ],
        "food_calories_household": [
            c
            for c in names
            if c.startswith("H_fitem_cal_") and not c.lower().endswith("_dk")
        ],
    }
    specs = {f: cols for f, cols in specs.items() if cols}
    gates = [
        c
        for c in names
        if re.fullmatch(r"(lvst|poul)_inc_D\d+", c) or c in ["loan_D", "land_ownerD"]
    ]
    ids = [
        c
        for c in [
            "hhid",
            "survey_wave",
            "branchid",
            "spotno",
            "hhno",
            "final_selected",
            "split9",
            "split11",
            "split14",
            "split18",
        ]
        if c in names
    ]
    if not {"hhid", "survey_wave"}.issubset(ids):
        raise ValueError("Required household/wave identifiers are missing.")
    usecols = list(
        dict.fromkeys(ids + gates + [c for cols in specs.values() for c in cols])
    )
    print(
        f"Reading {len(usecols)} columns from {meta.number_rows:,} rows, {meta.number_columns:,} source columns."
    )
    df, labels = pyreadstat.read_dta(
        str(DATA_PATH), usecols=usecols, apply_value_formats=False
    )
    source_labels = pd.DataFrame(
        {"column": labels.column_names, "label": labels.column_labels}
    )
    source_labels.to_csv(OUT / "tables" / "source_variable_dictionary.csv", index=False)
    df["year"] = pd.to_numeric(df["survey_wave"], errors="coerce").map(
        dict(enumerate(YEARS, start=1))
    )
    if df["year"].isna().any():
        raise ValueError(
            "Unexpected or missing survey-wave codes; inspect the dictionary."
        )
    df["hhid"] = df["hhid"].map(canonical_id)
    if df["hhid"].isna().any():
        raise ValueError("Missing household identifiers; resolve before analysis.")
    duplicates = df.duplicated(["hhid", "year"], keep=False)
    if duplicates.any():
        df.loc[duplicates, ids + ["year"]].to_csv(
            OUT / "tables" / "duplicate_keys.csv", index=False
        )
        raise ValueError(
            "Duplicate household-year keys detected. Resolve units rather than averaging them automatically."
        )
    cpi = load_cpi()
    deflator = df["year"].map(lambda y: cpi[2018] / cpi[y])
    rows = []
    for feature, cols in specs.items():
        values = (
            df[cols]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
        )
        before = values.notna().sum(axis=1)
        gate_fills = 0
        if USE_GATE_ZEROS and feature in [
            "livestock_income_real2018",
            "poultry_income_real2018",
        ]:
            prefix = "lvst" if feature.startswith("livestock") else "poul"
            for col in cols:
                suffix = re.search(r"\d+$", col).group()
                gate = f"{prefix}_inc_D{suffix}"
                if gate in df:
                    no = (
                        pd.to_numeric(df[gate], errors="coerce").eq(0)
                        & values[col].isna()
                    )
                    gate_fills += int(no.sum())
                    values.loc[no, col] = 0
        total = values.sum(axis=1, min_count=1)
        gate = {
            "debt_real2018": "loan_D",
            "owned_land_value_real2018": "land_ownerD",
        }.get(feature)
        if USE_GATE_ZEROS and gate in df:
            no = pd.to_numeric(df[gate], errors="coerce").eq(0) & total.isna()
            gate_fills += int(no.sum())
            total.loc[no] = 0
        df[feature] = (
            total if feature == "food_calories_household" else total * deflator
        )
        frac = values.notna().mean(axis=1)
        df[feature + "__component_fraction"] = frac
        rows.append(
            dict(
                feature=feature,
                source_columns=";".join(cols),
                source_column_count=len(cols),
                observed_rows=int(total.notna().sum()),
                gate_zero_fills=gate_fills,
                partial_component_rows=int(((before > 0) & (before < len(cols))).sum()),
                negative_aggregates=int(total.lt(0).sum()),
                definition=(
                    "Reported household food-calorie sum; not per capita"
                    if feature == "food_calories_household"
                    else "Reported component sum in 2018 BDT; partial totals remain an audit concern"
                ),
            )
        )
    # Baseline selection status is taken only from 2007, never backfilled from a future record.
    baseline = (
        df.loc[df["year"].eq(2007), ["hhid", "final_selected"]].copy()
        if "final_selected" in df
        else pd.DataFrame(columns=["hhid", "final_selected"])
    )
    baseline["final_selected"] = pd.to_numeric(
        baseline["final_selected"], errors="coerce"
    )
    status = baseline.set_index("hhid")["final_selected"].to_dict()
    df["selection_status"] = df["hhid"].map(status)
    keep = ["hhid", "year", "selection_status"] + [
        c
        for c in [
            "branchid",
            "spotno",
            "hhno",
            "split9",
            "split11",
            "split14",
            "split18",
        ]
        if c in df
    ]
    keep += list(specs) + [f + "__component_fraction" for f in specs]
    return df[keep].copy(), list(specs), pd.DataFrame(rows)


PANEL, FEATURES, SOURCE_AUDIT = read_panel()
if RUN_MODE != "synthetic":
    digest = hashlib.sha256()
    with DATA_PATH.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    provenance = dict(
        sha256=digest.hexdigest(),
        size_bytes=DATA_PATH.stat().st_size,
        source_name=DATA_PATH.name,
    )
else:
    provenance = dict(source="synthetic", seed=71, households=SYNTHETIC_HOUSEHOLDS)
provenance_path = OUT / "tables" / "source_fingerprint.json"
if provenance_path.exists() and json.loads(provenance_path.read_text()) != provenance:
    raise RuntimeError(
        "Dataset fingerprint changed in an existing run folder. Choose a new output root."
    )
provenance_path.write_text(stable_json(provenance), encoding="utf-8")
assert (
    provenance["sha256"]
    == "c3825d3e004d1b2df3756cc75e5b3176d37dbc087978bc3820881487fc8ac717"
), "Different source panel"
PANEL = PANEL.sort_values(["hhid", "year"]).reset_index(drop=True)
SOURCE_AUDIT.to_csv(OUT / "tables" / "aggregation_audit.csv", index=False)
PANEL.to_csv(OUT / "tables" / "household_states_real2018.csv", index=False)
coverage = (
    PANEL.groupby("year")[FEATURES].agg(["count", "median", "mean"]).reset_index()
)
coverage.columns = [
    "_".join(map(str, c)).strip("_") if isinstance(c, tuple) else c
    for c in coverage.columns
]
coverage.to_csv(OUT / "tables" / "state_coverage_by_wave.csv", index=False)
(
    pd.DataFrame(
        {
            f: PANEL.groupby("year")[f].apply(lambda s: s.notna().mean())
            for f in FEATURES
        }
    ).to_csv(OUT / "tables" / "state_observation_fraction.csv")
)
print("Households:", PANEL.hhid.nunique(), "| States:", FEATURES)

# A new internal split keeps households with the same original branch/spot/household identifier together.
HHIDS = np.array(sorted(PANEL.hhid.unique()))
if {"branchid", "spotno", "hhno"}.issubset(PANEL.columns):
    identifiers = PANEL[["hhid", "branchid", "spotno", "hhno"]].drop_duplicates()
    if identifiers[["branchid", "spotno", "hhno"]].isna().any().any():
        raise ValueError(
            "Original-household grouping identifiers contain missing values."
        )
    if identifiers.groupby("hhid").size().gt(1).any():
        raise ValueError(
            "A household maps to multiple origin identifiers; review linkage before splitting."
        )
    identifiers["origin_group"] = identifiers.apply(
        lambda r: "|".join(canonical_id(r[c]) for c in ["branchid", "spotno", "hhno"]),
        axis=1,
    )
    origin_map = identifiers.set_index("hhid").origin_group.to_dict()
else:
    if RUN_MODE != "synthetic":
        raise ValueError(
            "Required branch/spot/original-household identifiers are absent."
        )
    origin_map = {h: h for h in HHIDS}
origin_groups = np.array(sorted(set(origin_map.values())))
rng = np.random.default_rng(SPLIT_SEED)
order = rng.permutation(len(origin_groups))
a = int(0.6 * len(order))
b = int(0.8 * len(order))
group_split = {
    **{h: "train" for h in origin_groups[order[:a]]},
    **{h: "validation" for h in origin_groups[order[a:b]]},
    **{h: "test" for h in origin_groups[order[b:]]},
}
SPLIT = {h: group_split[origin_map[h]] for h in HHIDS}
manifest = pd.DataFrame(
    {
        "hhid": HHIDS,
        "origin_group": [origin_map[h] for h in HHIDS],
        "split": [SPLIT[h] for h in HHIDS],
    }
)
assert manifest.groupby("origin_group").split.nunique().max() == 1
manifest_path = OUT / "tables" / "household_split.csv"
if manifest_path.exists():
    old = pd.read_csv(manifest_path, dtype={"hhid": str, "origin_group": str})
    if not old.equals(manifest):
        raise RuntimeError("Existing split manifest differs; use a new run folder.")
manifest.to_csv(manifest_path, index=False)
N, J = len(HHIDS), len(FEATURES)
HINDEX = {h: i for i, h in enumerate(HHIDS)}
VALUES = np.full((N, len(YEARS), J), np.nan, dtype=np.float64)
PRESENT = np.zeros((N, len(YEARS)), dtype=bool)
STATIC = np.full((N, 2), 0.0, dtype=np.float32)
for hid, frame in PANEL.groupby("hhid", sort=False):
    i = HINDEX[hid]
    for _, row in frame.iterrows():
        t = int(np.flatnonzero(YEARS == int(row["year"]))[0])
        VALUES[i, t] = pd.to_numeric(row[FEATURES], errors="coerce").to_numpy(float)
        PRESENT[i, t] = True
    status = frame["selection_status"].iloc[0]
    STATIC[i] = [float(status) if pd.notna(status) else 0.0, float(pd.notna(status))]
TRAIN_IDS = np.array([HINDEX[h] for h in HHIDS if SPLIT[h] == "train"])
VAL_IDS = np.array([HINDEX[h] for h in HHIDS if SPLIT[h] == "validation"])
TEST_IDS = np.array([HINDEX[h] for h in HHIDS if SPLIT[h] == "test"])
FINAL_IDS = np.concatenate([TRAIN_IDS, VAL_IDS])
assert set(TRAIN_IDS).isdisjoint(VAL_IDS) and set(FINAL_IDS).isdisjoint(TEST_IDS)
PRIMARY_J = [FEATURES.index(f) for f in PRIMARY_TARGETS if f in FEATURES]
if len(PRIMARY_J) != len(PRIMARY_TARGETS):
    raise ValueError(
        "One or more prespecified primary outcomes are missing; do not silently change the endpoint set."
    )

# Report community overlap and attrition; a conservative origin identifier is not a verified full genealogy.
if "branchid" in PANEL:
    branch_audit = (
        PANEL[["hhid", "branchid"]].drop_duplicates().merge(manifest, on="hhid")
    )
    branch_audit.groupby("split").agg(
        branches=("branchid", "nunique"), households=("hhid", "nunique")
    ).to_csv(OUT / "tables" / "community_overlap_audit.csv")
attrition = []
for group, ids in [("train", TRAIN_IDS), ("validation", VAL_IDS), ("test", TEST_IDS)]:
    for t, year in enumerate(YEARS):
        attrition.append(
            dict(
                split=group,
                year=int(year),
                households_assigned=len(ids),
                households_observed=int(PRESENT[ids, t].sum()),
            )
        )
pd.DataFrame(attrition).to_csv(
    OUT / "tables" / "attrition_by_split_wave.csv", index=False
)


class StateTransform:
    def fit(self, ids, cutoff):
        raw = VALUES[ids][:, YEARS <= cutoff, :]
        z = np.sign(raw) * np.log1p(np.abs(raw))
        self.center = np.zeros(J)
        self.scale = np.ones(J)
        self.metric_scale = np.ones(J)
        self.count = np.isfinite(raw).sum(axis=(0, 1))
        self.guard_hits = 0
        for j in range(J):
            v = z[..., j][np.isfinite(z[..., j])]
            r = raw[..., j][np.isfinite(raw[..., j])]
            if len(v):
                self.center[j] = np.median(v)
                q = np.quantile(v, [0.25, 0.75])
                s = (q[1] - q[0]) / 1.349
                self.scale[j] = s if s > 1e-6 else max(float(np.std(v)), 1.0)
                qraw = np.quantile(r, [0.05, 0.95])
                sraw = qraw[1] - qraw[0]
                self.metric_scale[j] = (
                    sraw if sraw > 1e-6 else max(float(np.std(r)), 1.0)
                )
        return self

    def transform(self, raw):
        z = (np.sign(raw) * np.log1p(np.abs(raw)) - self.center) / self.scale
        return np.where(np.isfinite(z), z, 0.0).astype(np.float32)

    def inverse(self, z):
        v = np.asarray(z, dtype=np.float64) * self.scale + self.center
        hits = np.abs(v) > 60
        self.guard_hits += int(hits.sum())
        v = np.clip(v, -60, 60)  # Numeric overflow guard, always counted in the report.
        return np.sign(v) * np.expm1(np.abs(v))

    def dump(self, path):
        path.write_text(
            stable_json(
                dict(
                    features=FEATURES,
                    center=self.center.tolist(),
                    scale=self.scale.tolist(),
                    metric_scale=self.metric_scale.tolist(),
                    training_observed=self.count.tolist(),
                )
            ),
            encoding="utf-8",
        )


@dataclass
class ForecastWindow:
    hh: int
    origin: int
    end: int


def training_windows(ids, cutoff):
    end = int(np.flatnonzero(YEARS == cutoff)[0])
    result = []
    for i in ids:
        for o in range(end):
            if (
                PRESENT[i, o]
                and np.isfinite(VALUES[i, : o + 1]).any()
                and np.isfinite(VALUES[i, o + 1 : end + 1]).any()
            ):
                result.append(ForecastWindow(int(i), o, end))
    # Same sample budget and same windows across model families; no outcome-specific cap.
    if len(result) > MAX_TRAIN_WINDOWS:
        pick = np.random.default_rng(SPLIT_SEED + 17).choice(
            len(result), MAX_TRAIN_WINDOWS, replace=False
        )
        result = [result[k] for k in sorted(pick)]
    return result


def evaluation_windows(ids, origin, end):
    o = int(np.flatnonzero(YEARS == origin)[0])
    e = int(np.flatnonzero(YEARS == end)[0])
    return [
        ForecastWindow(int(i), o, e)
        for i in ids
        if PRESENT[i, o] and np.isfinite(VALUES[i, : o + 1]).any()
    ]


def initial_history(window, transform):
    raw = VALUES[window.hh, : window.origin + 1]
    x = transform.transform(raw)
    mask = np.isfinite(raw).astype(np.float32)
    generated = np.zeros(len(x), dtype=np.float32)
    times = (YEARS[: window.origin + 1] - YEARS[0]).astype(np.float32)
    return x, mask, generated, times


def tabular_input(x, mask, generated, times, delta, static):
    # Right-aligned fixed history makes the entire available history accessible to tabular baselines.
    width = 4
    start = width - len(x)
    if start < 0:
        raise ValueError(
            "More history steps than the configured five-wave panel supports."
        )
    xx = np.zeros((width, J), np.float32)
    mm = np.zeros_like(xx)
    gg = np.zeros(width, np.float32)
    tt = np.zeros(width, np.float32)
    pp = np.zeros(width, np.float32)
    xx[start:] = x
    mm[start:] = mask
    gg[start:] = generated
    tt[start:] = (times - times[-1]) / 10.0
    pp[start:] = 1.0
    return np.concatenate(
        [xx.ravel(), mm.ravel(), gg, tt, pp, [delta / 10.0], np.asarray(static)]
    ).astype(np.float32)


def tabular_training(windows, transform):
    xx = []
    yy = []
    masks = []
    for w in windows:
        x, m, g, t = initial_history(w, transform)
        xx.append(
            tabular_input(
                x, m, g, t, float(YEARS[w.origin + 1] - YEARS[w.origin]), STATIC[w.hh]
            )
        )
        raw = VALUES[w.hh, w.origin + 1]
        yy.append(transform.transform(raw))
        masks.append(np.isfinite(raw))
    return np.asarray(xx), np.asarray(yy), np.asarray(masks)


SELECTION_TRANSFORM = StateTransform().fit(TRAIN_IDS, TRAIN_CUTOFF)
SELECTION_WINDOWS = training_windows(TRAIN_IDS, TRAIN_CUTOFF)
VALIDATION_WINDOWS = evaluation_windows(VAL_IDS, 2007, VALIDATION_END)
FINAL_TRANSFORM = StateTransform().fit(FINAL_IDS, FINAL_TRAIN_CUTOFF)
FINAL_WINDOWS = training_windows(FINAL_IDS, FINAL_TRAIN_CUTOFF)
SELECTION_TRANSFORM.dump(OUT / "tables" / "selection_transform.json")
FINAL_TRANSFORM.dump(OUT / "tables" / "final_transform.json")
for label, windows in [("selection", SELECTION_WINDOWS), ("final", FINAL_WINDOWS)]:
    pd.DataFrame(
        [
            dict(
                hhid=HHIDS[w.hh],
                origin=int(YEARS[w.origin]),
                last_training_year=int(YEARS[w.end]),
            )
            for w in windows
        ]
    ).to_csv(OUT / "tables" / f"{label}_training_windows.csv", index=False)
print(
    "Training windows:",
    len(SELECTION_WINDOWS),
    "| Final windows:",
    len(FINAL_WINDOWS),
    "| Validation households:",
    len(VALIDATION_WINDOWS),
)

label_audit = []
for stage, windows in [("selection", SELECTION_WINDOWS), ("final", FINAL_WINDOWS)]:
    for j, feature in enumerate(FEATURES):
        one = sum(int(np.isfinite(VALUES[w.hh, w.origin + 1, j])) for w in windows)
        multi = sum(
            int(np.isfinite(VALUES[w.hh, w.origin + 1 : w.end + 1, j]).sum())
            for w in windows
        )
        label_audit.append(
            dict(
                stage=stage,
                target=feature,
                one_step_label_occurrences=one,
                multistep_label_occurrences=multi,
                note="Repeated horizons are training occurrences, not independent households.",
            )
        )
pd.DataFrame(label_audit).to_csv(
    OUT / "tables" / "training_supervision_budget.csv", index=False
)


class AttentionDynamics(nn.Module):
    def __init__(
        self, d=32, heads=4, layers=2, use_mask=True, use_time=True, dropout=0.1
    ):
        super().__init__()
        self.use_mask = use_mask
        self.use_time = use_time
        self.d = d
        self.value = nn.Linear(1, d)
        self.feature = nn.Embedding(J, d)
        self.order = nn.Embedding(4, d)
        self.mask_embed = nn.Linear(1, d, bias=False)
        self.generated_embed = nn.Linear(1, d, bias=False)
        self.time_embed = nn.Sequential(nn.Linear(2, d), nn.Tanh())
        layer = nn.TransformerEncoderLayer(
            d,
            heads,
            dim_feedforward=d * 2,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.query = nn.Linear(J + 3, d)
        self.pool = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.output = nn.Sequential(nn.Linear(d + J, d), nn.GELU(), nn.Linear(d, J))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def encode(self, x, m, g, t, delta, static):
        b, k, j = x.shape
        tok = (
            self.value(x.unsqueeze(-1))
            + self.feature(torch.arange(J, device=x.device))[None, None, :, :]
        )
        tok = tok + self.order(torch.arange(k, device=x.device))[None, :, None, :]
        if self.use_mask:
            tok = tok + self.mask_embed(m.unsqueeze(-1))
        tok = tok + self.generated_embed(g[:, :, None, None]).expand(-1, -1, J, -1)
        rel = (t - t[:, -1:]) / 10.0
        gaps = (
            torch.cat([torch.zeros_like(t[:, :1]), t[:, 1:] - t[:, :-1]], dim=1) / 10.0
        )
        if not self.use_time:
            rel = rel * 0.0
            gaps = gaps * 0.0
            delta = delta * 0.0
        tok = tok + self.time_embed(torch.stack([rel, gaps], dim=-1))[:, :, None, :]
        tokens = self.encoder(tok.reshape(b, k * J, self.d))
        query = self.query(
            torch.cat([x[:, -1], (delta / 10.0)[:, None], static], dim=-1)
        )[:, None, :]
        rep, weights = self.pool(
            query, tokens, tokens, need_weights=True, average_attn_weights=False
        )
        return rep[:, 0], weights

    def forward(self, x, m, g, t, delta, static, return_embedding=False):
        rep, weights = self.encode(x, m, g, t, delta, static)
        pred = x[:, -1] + self.output(torch.cat([rep, x[:, -1]], dim=-1))
        return (pred, rep, weights) if return_embedding else pred


class HistoryMLP(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        dim = 4 * J * 2 + 4 * 3 + 3
        self.net = nn.Sequential(
            nn.Linear(dim, width),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(width, width),
            nn.GELU(),
        )
        self.output = nn.Linear(width, J)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x, m, g, t, delta, static, return_embedding=False):
        b, k, _ = x.shape
        pad = 4 - k
        xx = F.pad(x, (0, 0, pad, 0))
        mm = F.pad(m, (0, 0, pad, 0))
        gg = F.pad(g, (pad, 0))
        tt = F.pad((t - t[:, -1:]) / 10.0, (pad, 0))
        pp = F.pad(torch.ones((b, k), device=x.device), (pad, 0))
        inp = torch.cat(
            [xx.flatten(1), mm.flatten(1), gg, tt, pp, (delta / 10.0)[:, None], static],
            dim=1,
        )
        rep = self.net(inp)
        pred = x[:, -1] + self.output(rep)
        return (pred, rep, None) if return_embedding else pred


class DecayGRU(nn.Module):
    # Regression adaptation inspired by GRU-D; not an official pretrained GRU-D checkpoint.
    def __init__(self, d=32):
        super().__init__()
        self.d = d
        self.decay_a = nn.Parameter(torch.ones(J) * 0.1)
        self.decay_b = nn.Parameter(torch.zeros(J))
        self.hidden_decay = nn.Linear(J, d)
        self.cell = nn.GRUCell(J * 2 + 3, d)
        self.head = nn.Sequential(nn.Linear(d + 3, d), nn.Tanh(), nn.Linear(d, J))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, m, g, t, delta, static, return_embedding=False):
        b, k, _ = x.shape
        h = x.new_zeros((b, self.d))
        last = x.new_zeros((b, J))
        elapsed = x.new_zeros((b, J))
        for q in range(k):
            gap = (t[:, q] - t[:, q - 1]) if q else torch.zeros_like(t[:, q])
            elapsed = elapsed + gap[:, None]
            available = torch.maximum(m[:, q], g[:, q, None].expand(-1, J))
            gamma = torch.exp(-F.relu(elapsed / 10.0 * self.decay_a + self.decay_b))
            filled = available * x[:, q] + (1 - available) * (gamma * last)
            h = h * torch.exp(-F.relu(self.hidden_decay(elapsed / 10.0)))
            inp = torch.cat([filled, m[:, q], g[:, q, None], static], dim=-1)
            h = self.cell(inp, h)
            last = available * x[:, q] + (1 - available) * last
            elapsed = (1 - available) * elapsed
        pred = x[:, -1] + self.head(
            torch.cat([h, (delta / 10.0)[:, None], static], dim=-1)
        )
        return (pred, h, None) if return_embedding else pred


VARIANTS = {
    "attention_full": dict(
        kind="attention", multi=True, loss="huber", use_mask=True, use_time=True
    ),
    "ablation_no_attention": dict(kind="mlp", multi=True, loss="huber"),
    "ablation_no_time": dict(
        kind="attention", multi=True, loss="huber", use_mask=True, use_time=False
    ),
    "ablation_no_mask": dict(
        kind="attention", multi=True, loss="huber", use_mask=False, use_time=True
    ),
    "ablation_one_step": dict(
        kind="attention", multi=False, loss="huber", use_mask=True, use_time=True
    ),
    "ablation_mse": dict(
        kind="attention", multi=True, loss="mse", use_mask=True, use_time=True
    ),
    "grud_regression": dict(kind="grud", multi=False, loss="huber"),
}


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_neural(name, config):
    v = VARIANTS[name]
    if v["kind"] == "attention":
        return AttentionDynamics(
            d=config["d"], use_mask=v["use_mask"], use_time=v["use_time"]
        )
    if v["kind"] == "grud":
        return DecayGRU(d=config["d"])
    # Match trainable parameter count approximately, rather than pretending exact architectural equivalence.
    ref = parameter_count(AttentionDynamics(d=config["d"]))
    candidates = range(16, 257, 4)
    width = min(candidates, key=lambda w: abs(parameter_count(HistoryMLP(w)) - ref))
    return HistoryMLP(width)


TABPFN_CHECKPOINT = None
TABPFN_REVISION = None


def prepare_pretrained():
    global TABPFN_CHECKPOINT, TABPFN_REVISION
    if not TRY_PRETRAINED:
        log_status(
            "pretrained",
            "tabpfn_v2",
            "disabled",
            "Disabled by run mode or configuration.",
        )
        return
    try:
        from huggingface_hub import HfApi, hf_hub_download

        repo = "Prior-Labs/TabPFN-v2-reg"
        info = HfApi().model_info(repo, revision=TABPFN_COMMIT)
        TABPFN_REVISION = info.sha
        TABPFN_CHECKPOINT = hf_hub_download(
            repo_id=repo,
            filename="tabpfn-v2-regressor-v2_default.ckpt",
            revision=TABPFN_REVISION,
            cache_dir=str(OUTPUT_ROOT / "pretrained_cache"),
        )
        from tabpfn import TabPFNRegressor

        (OUT / "tables" / "pretrained_provenance.json").write_text(
            stable_json(
                dict(
                    repo=repo,
                    revision=TABPFN_REVISION,
                    filename=Path(TABPFN_CHECKPOINT).name,
                    version=importlib.metadata.version("tabpfn"),
                    source="https://huggingface.co/Prior-Labs/TabPFN-v2-reg",
                    training_data="External pretrained weights; zero gradient fine-tuning in this study.",
                )
            ),
            encoding="utf-8",
        )
        log_status(
            "pretrained",
            "tabpfn_v2",
            "available",
            f"Pinned Hugging Face revision {TABPFN_REVISION}",
        )
    except Exception as exc:
        TABPFN_CHECKPOINT = None
        log_status(
            "pretrained", "tabpfn_v2", "unavailable", f"{type(exc).__name__}: {exc}"
        )


class TabularDynamics:
    def __init__(self, name, config, seed):
        self.name = name
        self.config = config
        self.seed = seed
        self.models = {}
        self.train_counts = {}

    def fit(self, windows, transform):
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        x, y, mask = tabular_training(windows, transform)
        for j in range(J):
            if FEATURES[j] not in selected:
                continue
            valid = mask[:, j]
            self.train_counts[FEATURES[j]] = int(valid.sum())
            if valid.sum() < 10:
                continue
            if self.name == "ridge":
                est = make_pipeline(StandardScaler(), Ridge(alpha=self.config["alpha"]))
            elif self.name == "random_forest":
                est = RandomForestRegressor(
                    n_estimators=200 if RUN_MODE == "full" else 30,
                    min_samples_leaf=self.config["leaf"],
                    max_features=1.0,
                    random_state=self.seed,
                    n_jobs=CPU_THREADS,
                )
            elif self.name == "hist_gradient_boosting":
                est = HistGradientBoostingRegressor(
                    max_iter=200 if RUN_MODE == "full" else 35,
                    max_leaf_nodes=self.config["leaves"],
                    l2_regularization=1.0,
                    random_state=self.seed,
                )
            elif self.name == "tabpfn_v2":
                if TABPFN_CHECKPOINT is None:
                    raise RuntimeError(
                        "Pretrained weights unavailable; model is not substituted."
                    )
                from tabpfn import TabPFNRegressor
                from tabpfn.constants import ModelVersion

                est = TabPFNRegressor.create_default_for_version(
                    ModelVersion.V2,
                    model_path=TABPFN_CHECKPOINT,
                    device=str(DEVICE),
                    n_estimators=TABPFN_ESTIMATORS,
                    random_state=self.seed,
                    ignore_pretraining_limits=True,
                )
            else:
                raise ValueError(self.name)
            est.fit(x[valid], y[valid, j])
            self.models[j] = est
        return self

    def step(self, x, m, g, t, delta, static):
        design = np.stack(
            [
                tabular_input(a, b, c, d, float(e), s)
                for a, b, c, d, e, s in zip(x, m, g, t, delta, static)
            ]
        )
        pred = x[:, -1].copy()
        for j, est in self.models.items():
            pred[:, j] = np.asarray(est.predict(design)).reshape(-1)
        return pred


class PersistenceDynamics:
    def step(self, x, m, g, t, delta, static):
        b, k, _ = x.shape
        out = np.zeros((b, J), np.float32)
        seen = np.zeros((b, J), bool)
        for q in range(k - 1, -1, -1):
            available = (m[:, q] > 0) | (g[:, q, None] > 0)
            update = available & ~seen
            out[update] = x[:, q][update]
            seen |= available
        return out


selected = PRIMARY_TARGETS


def as_tensor(x):
    return torch.as_tensor(x, dtype=torch.float32, device=DEVICE)


def forecast(
    model, windows, transform, protocol, seed=0, model_name="model", batch_size=256
):
    records = []
    buckets = defaultdict(list)
    for w in windows:
        buckets[(w.origin, w.end)].append(w)
    is_neural = isinstance(model, nn.Module)
    if is_neural:
        model.eval()
    for (origin, end), group in buckets.items():
        for start in range(0, len(group), batch_size):
            ww = group[start : start + batch_size]
            histories = [initial_history(w, transform) for w in ww]
            x = np.stack([h[0] for h in histories])
            m = np.stack([h[1] for h in histories])
            g = np.stack([h[2] for h in histories])
            t = np.stack([h[3] for h in histories])
            static = STATIC[[w.hh for w in ww]]
            base = []
            for w in ww:
                value = np.full(J, np.nan)
                for q in range(w.origin, -1, -1):
                    v = VALUES[w.hh, q]
                    take = ~np.isfinite(value) & np.isfinite(v)
                    value[take] = v[take]
                base.append(value)
            base = np.stack(base)
            for step in range(origin + 1, end + 1):
                delta = np.full(len(ww), YEARS[step] - YEARS[step - 1], np.float32)
                if is_neural:
                    with torch.no_grad():
                        pred = (
                            model(
                                as_tensor(x),
                                as_tensor(m),
                                as_tensor(g),
                                as_tensor(t),
                                as_tensor(delta),
                                as_tensor(static),
                            )
                            .cpu()
                            .numpy()
                        )
                else:
                    pred = model.step(x, m, g, t, delta, static)
                if not np.isfinite(pred).all():
                    raise FloatingPointError(f"Non-finite predictions: {model_name}")
                raw_pred = (
                    base.copy()
                    if isinstance(model, PersistenceDynamics)
                    else transform.inverse(pred)
                )
                support = getattr(model, "support", np.ones(J, bool))
                if isinstance(model, TabularDynamics):
                    support = np.array([j in model.models for j in range(J)])
                for i, w in enumerate(ww):
                    for j, f in enumerate(FEATURES):
                        actual = VALUES[w.hh, step, j]
                        records.append(
                            dict(
                                protocol=protocol,
                                model=model_name,
                                seed=seed,
                                hhid=HHIDS[w.hh],
                                origin_group=origin_map[HHIDS[w.hh]],
                                origin=int(YEARS[origin]),
                                year=int(YEARS[step]),
                                horizon=step - origin,
                                elapsed_years=int(YEARS[step] - YEARS[origin]),
                                target=f,
                                actual=actual,
                                prediction=(
                                    float(raw_pred[i, j]) if support[j] else np.nan
                                ),
                                persistence=float(base[i, j]),
                                paired=bool(
                                    np.isfinite(actual) and np.isfinite(base[i, j])
                                ),
                                initial_observed_fraction=float(
                                    np.isfinite(VALUES[w.hh, : origin + 1]).mean()
                                ),
                                selection_status=(
                                    float(STATIC[w.hh, 0])
                                    if STATIC[w.hh, 1]
                                    else np.nan
                                ),
                            )
                        )
                # No future observations, observed masks, or future selection flags are injected.
                x = np.concatenate([x, pred[:, None, :]], axis=1)
                m = np.concatenate([m, np.zeros_like(pred[:, None, :])], axis=1)
                g = np.concatenate([g, np.ones((len(ww), 1), np.float32)], axis=1)
                t = np.concatenate(
                    [t, np.full((len(ww), 1), YEARS[step] - YEARS[0], np.float32)],
                    axis=1,
                )
    return pd.DataFrame(records)
