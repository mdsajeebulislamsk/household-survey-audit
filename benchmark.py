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

DATA_PATH = Path("private/panel.dta")
OUTPUT_ROOT = Path("private/benchmark")
RUN_MODE = "full"  # 'full', 'quick', or 'synthetic'
SEEDS = [11, 29, 47]
SPLIT_SEED = 20261016
MAX_TRAIN_WINDOWS = 6000  # Identical window budget for every learned family
MAX_EPOCHS = 100
PATIENCE = 12
BATCH_SIZE = 256
N_BOOTSTRAP = 2000
CPU_THREADS = min(4, os.cpu_count() or 1)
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


prepare_pretrained()

import torch

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is unavailable in this notebook kernel. "
        "Select the CUDA-enabled Python environment and restart the kernel."
    )

DEVICE = torch.device("cuda:0")
torch.cuda.set_device(DEVICE)
with torch.no_grad():
    _cuda_probe = torch.ones((16, 16), device=DEVICE)
    _cuda_probe_result = _cuda_probe @ _cuda_probe
    torch.cuda.synchronize(DEVICE)
del _cuda_probe, _cuda_probe_result
print(
    "CUDA verified:",
    torch.cuda.get_device_name(DEVICE),
    "| PyTorch:",
    torch.__version__,
    flush=True,
)

from contextlib import contextmanager
from datetime import datetime, timezone
import threading
from tqdm.auto import tqdm

# Set True only for an incomplete diagnostic run; restore False for the study.
SKIP_PRETRAINED_FOR_DIAGNOSTIC = False
REUSE_COMPLETED_SELECTION = True

_progress_out = str(OUT.resolve())
_same_session = globals().get("_PROGRESS_SELECTION_OUT", _progress_out) == _progress_out
_saved_selected = (
    dict(globals().get("SELECTED", {}))
    if REUSE_COMPLETED_SELECTION and _same_session
    else {}
)
_saved_selection_log = list(globals().get("SELECTION_LOG", [])) if _same_session else []
_saved_training_log = list(globals().get("TRAINING_LOG", [])) if _same_session else []
_PROGRESS_SELECTION_OUT = _progress_out


def _progress_event(event, operation, **extra):
    path = OUT / "logs" / "progress_events.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = dict(
        time_utc=datetime.now(timezone.utc).isoformat(),
        event=event,
        operation=operation,
        **extra,
    )
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, default=str) + "\n")


@contextmanager
def _timed_operation(label):
    # Timer only: refreshing this display does not prove the underlying call advances.
    started = time.perf_counter()
    _progress_event("start", label)
    timer = tqdm(
        total=None,
        desc=label,
        unit="completed calls",
        leave=False,
        bar_format="{desc} | elapsed {elapsed}{postfix}",
    )
    stop = threading.Event()

    def heartbeat():
        while not stop.wait(5):
            timer.set_postfix_str("waiting for call; internal percentage unavailable")
            timer.refresh()

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    status = "completed"
    try:
        yield
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        raise
    finally:
        stop.set()
        thread.join(timeout=1)
        timer.close()
        seconds = time.perf_counter() - started
        _progress_event(status, label, seconds=seconds)
        tqdm.write(f"[{status}] {label}: {seconds:.1f} s")


print(
    f"Device: {DEVICE}; mode: {RUN_MODE}; selection windows: {len(SELECTION_WINDOWS)}; "
    f"validation households: {len(VALIDATION_WINDOWS)}",
    flush=True,
)
if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(DEVICE), flush=True)
else:
    print("CUDA is not active in this kernel. TabPFN will use the CPU.", flush=True)
print("Progress events:", OUT / "logs" / "progress_events.jsonl", flush=True)


def _tabular_fit_with_progress(self, windows, transform):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x, y, mask = tabular_training(windows, transform)
    with tqdm(
        total=J, desc=f"{self.name}: fit targets", unit="target", leave=False
    ) as bar:
        for j in range(J):
            valid = mask[:, j]
            self.train_counts[FEATURES[j]] = int(valid.sum())
            if valid.sum() < 10:
                bar.update(1)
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
            bar.set_postfix_str(FEATURES[j])
            with _timed_operation(
                f"{self.name}: fit {FEATURES[j]} ({int(valid.sum())} labels)"
            ):
                est.fit(x[valid], y[valid, j])
            self.models[j] = est
            bar.update(1)
    return self


TabularDynamics.fit = _tabular_fit_with_progress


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
    total_steps = sum(
        ((len(group) + batch_size - 1) // batch_size) * (end - origin)
        for (origin, end), group in buckets.items()
    )
    with tqdm(
        total=total_steps,
        desc=f"{model_name}: {protocol} forecast",
        unit="batch-step",
        leave=False,
    ) as progress:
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
                        if getattr(model, "name", None) == "tabpfn_v2":
                            with _timed_operation(
                                f"TabPFN predict batch {start//batch_size+1}, year {YEARS[step]}, {len(ww)} households"
                            ):
                                pred = model.step(x, m, g, t, delta, static)
                        else:
                            pred = model.step(x, m, g, t, delta, static)
                    if not np.isfinite(pred).all():
                        raise FloatingPointError(
                            f"Non-finite predictions: {model_name}"
                        )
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
                    progress.set_postfix(year=int(YEARS[step]))
                    progress.update(1)
    return pd.DataFrame(records)


def final_validation_score(frame, transform, end=VALIDATION_END):
    scores = []
    for f in PRIMARY_TARGETS:
        part = frame.loc[frame.target.eq(f) & frame.year.eq(end) & frame.paired]
        part = part.dropna(subset=["actual", "prediction"])
        if len(part):
            scores.append(
                np.mean(np.abs(part.actual - part.prediction))
                / transform.metric_scale[FEATURES.index(f)]
            )
    return float(np.mean(scores)) if len(scores) == len(PRIMARY_J) else float("inf")


def balanced_masked_loss(pred, true, mask, kind="huber"):
    errors = (
        F.huber_loss(pred, true, reduction="none", delta=1.0)
        if kind == "huber"
        else (pred - true).square()
    )
    count = mask.sum(dim=0)
    available = count > 0
    by_target = (errors * mask).sum(dim=0) / count.clamp_min(1.0)
    return by_target[available].mean() if available.any() else pred.sum() * 0.0


def neural_batch_loss(model, windows, transform, variant, config):
    histories = [initial_history(w, transform) for w in windows]
    x = as_tensor(np.stack([h[0] for h in histories]))
    m = as_tensor(np.stack([h[1] for h in histories]))
    g = as_tensor(np.stack([h[2] for h in histories]))
    t = as_tensor(np.stack([h[3] for h in histories]))
    static = as_tensor(STATIC[[w.hh for w in windows]])
    origin, end = windows[0].origin, windows[0].end
    losses = []
    observed_horizon = []
    for step in range(origin + 1, end + 1):
        delta = as_tensor(np.full(len(windows), YEARS[step] - YEARS[step - 1]))
        pred = model(x, m, g, t, delta, static)
        raw = np.stack([VALUES[w.hh, step] for w in windows])
        mask = as_tensor(np.isfinite(raw).astype(np.float32))
        true = as_tensor(transform.transform(raw))
        observed_horizon.append(bool(mask.sum().item() > 0))
        losses.append(balanced_masked_loss(pred, true, mask, VARIANTS[variant]["loss"]))
        if not VARIANTS[variant]["multi"]:
            break
        x = torch.cat([x, pred[:, None, :]], dim=1)
        m = torch.cat([m, torch.zeros_like(pred[:, None, :])], dim=1)
        g = torch.cat([g, torch.ones((len(windows), 1), device=DEVICE)], dim=1)
        t = torch.cat(
            [t, as_tensor(np.full((len(windows), 1), YEARS[step] - YEARS[0]))], dim=1
        )
    if not losses:
        return x.sum() * 0.0
    later = [loss for loss, seen in zip(losses[1:], observed_horizon[1:]) if seen]
    return (
        losses[0] + config["rollout_lambda"] * torch.stack(later).mean()
        if later
        else losses[0]
    )


def fit_neural(
    name,
    config,
    seed,
    windows,
    transform,
    validation=None,
    epochs=None,
    stage="selection",
):
    set_seed(seed)
    model = build_neural(name, config).to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=1e-4
    )
    buckets = defaultdict(list)
    for w in windows:
        buckets[(w.origin, w.end)].append(w)
    best = float("inf")
    best_epoch = 0
    best_state = None
    bad = 0
    history = []
    max_epochs = epochs or MAX_EPOCHS
    epoch_bar = tqdm(
        range(1, max_epochs + 1),
        desc=f"{stage}: {name}, seed {seed}",
        unit="epoch",
        leave=True,
    )
    try:
        for epoch in epoch_bar:
            model.train()
            total = 0.0
            n = 0
            keys = list(buckets)
            random.shuffle(keys)
            batch_count = sum(
                (len(group) + BATCH_SIZE - 1) // BATCH_SIZE
                for group in buckets.values()
            )
            batch_bar = tqdm(
                total=batch_count,
                desc=f"{name}: epoch {epoch} batches",
                unit="batch",
                leave=False,
            )
            for key in keys:
                group = buckets[key]
                order = np.random.permutation(len(group))
                for start in range(0, len(order), BATCH_SIZE):
                    batch = [group[k] for k in order[start : start + BATCH_SIZE]]
                    optimizer.zero_grad(set_to_none=True)
                    loss = neural_batch_loss(model, batch, transform, name, config)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite training loss.")
                    if loss.requires_grad:
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                    total += float(loss.detach()) * len(batch)
                    n += len(batch)
                    batch_bar.set_postfix(
                        loss=f"{float(loss.detach()):.5f}", refresh=False
                    )
                    batch_bar.update(1)
            batch_bar.close()
            val_score = np.nan
            evaluate = validation is not None and (
                epoch == 1 or epoch % 5 == 0 or epoch == max_epochs
            )
            if evaluate:
                val_score = final_validation_score(
                    forecast(model, validation, transform, "validation"), transform
                )
                if val_score < best:
                    best = val_score
                    best_epoch = epoch
                    best_state = copy.deepcopy(model.state_dict())
                    bad = 0
                else:
                    bad += 5
            history.append(
                dict(
                    stage=stage,
                    model=name,
                    seed=seed,
                    epoch=epoch,
                    loss=total / max(n, 1),
                    validation_score=val_score,
                    parameters=parameter_count(model),
                    **config,
                )
            )
            if epoch == 1 or epoch % 20 == 0 or epoch == max_epochs:
                print(
                    f"{stage} {name} seed={seed} epoch={epoch} loss={total/max(n,1):.5f} val={val_score:.5f}",
                    flush=True,
                )
            epoch_bar.set_postfix(
                loss=f"{total/max(n,1):.5f}", val=f"{val_score:.5f}", best=f"{best:.5f}"
            )
            if validation is not None and bad >= PATIENCE:
                break
    finally:
        epoch_bar.close()
        if "batch_bar" in locals():
            batch_bar.close()
    if validation is not None:
        if best_state is None:
            raise RuntimeError(f"No usable validation score for {name}.")
        model.load_state_dict(best_state)
    else:
        best_epoch = max_epochs
    model.support = np.array(
        [
            any(
                np.isfinite(
                    VALUES[
                        w.hh,
                        w.origin
                        + 1 : (w.end + 1 if VARIANTS[name]["multi"] else w.origin + 2),
                        j,
                    ]
                ).any()
                for w in windows
            )
            for j in range(J)
        ]
    )
    return model, best_epoch, best, pd.DataFrame(history)


CANDIDATES = {
    "ridge": [dict(alpha=1.0), dict(alpha=10.0)],
    "random_forest": [dict(leaf=5), dict(leaf=15)],
    "hist_gradient_boosting": [dict(leaves=15), dict(leaves=31)],
    "tabpfn_v2": [dict(checkpoint="v2_default")],
}
NEURAL_CANDIDATES = [
    dict(d=32, lr=1e-3, rollout_lambda=1.0),
    dict(d=32, lr=3e-4, rollout_lambda=1.0),
]
SELECTED = _saved_selected
SELECTION_LOG = _saved_selection_log
TRAINING_LOG = _saved_training_log


def _save_selection_progress():
    (OUT / "selected_models.json").write_text(stable_json(SELECTED), encoding="utf-8")
    pd.DataFrame(SELECTION_LOG).to_csv(
        OUT / "tables" / "validation_model_selection.csv", index=False
    )
    if TRAINING_LOG:
        pd.concat(TRAINING_LOG, ignore_index=True).to_csv(
            OUT / "tables" / "training_history_selection.csv", index=False
        )


def _selection_done(name):
    item = SELECTED.get(name)
    if not isinstance(item, dict) or not np.isfinite(
        item.get("validation_score", np.nan)
    ):
        return False
    if name in CANDIDATES and item.get("config") not in CANDIDATES[name]:
        return False
    if name in VARIANTS and not item.get("epochs"):
        return False
    return True


_save_selection_progress()


# Tune only on disjoint validation households and outcomes through 2014.
for name in tqdm(
    ["ridge", "random_forest", "hist_gradient_boosting", "tabpfn_v2"],
    desc="Select tabular models",
    unit="model",
):
    if name == "tabpfn_v2" and SKIP_PRETRAINED_FOR_DIAGNOSTIC:
        SELECTED.pop(name, None)
        log_status(
            "selection",
            name,
            "skipped",
            "Diagnostic only; pretrained comparison remains incomplete.",
        )
        _save_selection_progress()
        continue
    if name == "tabpfn_v2" and TABPFN_CHECKPOINT is None:
        continue
    if _selection_done(name):
        tqdm.write(f"Reusing completed selection: {name}")
        continue
    best_score = float("inf")
    best_config = None
    for config in tqdm(
        CANDIDATES[name],
        desc=f"{name}: candidate configurations",
        unit="config",
        leave=False,
    ):
        try:
            started = time.perf_counter()
            model = TabularDynamics(name, config, SEEDS[0]).fit(
                SELECTION_WINDOWS, SELECTION_TRANSFORM
            )
            score = final_validation_score(
                forecast(model, VALIDATION_WINDOWS, SELECTION_TRANSFORM, "validation"),
                SELECTION_TRANSFORM,
            )
            SELECTION_LOG.append(
                dict(
                    model=name,
                    config=stable_json(config),
                    validation_score=score,
                    seconds=time.perf_counter() - started,
                )
            )
            if score < best_score:
                best_score, best_config = score, config
            del model
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
        except Exception as exc:
            log_status("selection", name, "failed", f"{type(exc).__name__}: {exc}")
            if name == "tabpfn_v2":
                break
            raise
    if best_config is not None:
        SELECTED[name] = dict(
            config=best_config, epochs=None, validation_score=best_score
        )
        log_status("selection", name, "selected", best_config)
        _save_selection_progress()

for name in tqdm(
    ["attention_full", "grud_regression"], desc="Select neural models", unit="model"
):
    if _selection_done(name):
        tqdm.write(f"Reusing completed selection: {name}")
        continue
    best_score = float("inf")
    chosen = None
    for config in tqdm(
        NEURAL_CANDIDATES,
        desc=f"{name}: candidate configurations",
        unit="config",
        leave=False,
    ):
        model, ep, score, hist = fit_neural(
            name,
            config,
            SEEDS[0],
            SELECTION_WINDOWS,
            SELECTION_TRANSFORM,
            VALIDATION_WINDOWS,
        )
        TRAINING_LOG.append(hist)
        SELECTION_LOG.append(
            dict(
                model=name,
                config=stable_json(config),
                validation_score=score,
                epochs=ep,
            )
        )
        if score < best_score:
            best_score = score
            chosen = dict(config=config, epochs=ep, validation_score=score)
        del model
    SELECTED[name] = chosen
    log_status("selection", name, "selected", chosen)
    _save_selection_progress()

# Ablations share the selected full-model hyperparameters. Only early stopping is re-estimated on validation.
for name in tqdm(list(VARIANTS), desc="Select ablations", unit="variant"):
    if not name.startswith("ablation_"):
        continue
    if _selection_done(name):
        tqdm.write(f"Reusing completed selection: {name}")
        continue
    config = SELECTED["attention_full"]["config"]
    model, ep, score, hist = fit_neural(
        name,
        config,
        SEEDS[0],
        SELECTION_WINDOWS,
        SELECTION_TRANSFORM,
        VALIDATION_WINDOWS,
    )
    TRAINING_LOG.append(hist)
    SELECTED[name] = dict(config=config, epochs=ep, validation_score=score)
    SELECTION_LOG.append(
        dict(model=name, config=stable_json(config), validation_score=score, epochs=ep)
    )
    del model
    _save_selection_progress()
pd.DataFrame(SELECTION_LOG).to_csv(
    OUT / "tables" / "validation_model_selection.csv", index=False
)
pd.concat(TRAINING_LOG, ignore_index=True).to_csv(
    OUT / "tables" / "training_history_selection.csv", index=False
)
(OUT / "selected_models.json").write_text(stable_json(SELECTED), encoding="utf-8")
print("Validation selection complete. Final training will not use 2018 outcomes.")

# All settings are frozen before this cell reads held-out 2018 outcomes for scoring.
protocols = {
    "retrospective_rollout_2007": evaluation_windows(TEST_IDS, 2007, 2018),
    "future_one_step_2014": evaluation_windows(TEST_IDS, 2014, 2018),
    "calorie_one_step_2011": evaluation_windows(TEST_IDS, 2011, 2014),
}
PREDICTION_FILES = []
FINAL_TRAIN_LOG = []
MODEL_COST = []
EMBED_MODEL = None
for seed in SEEDS:
    names = [
        "persistence",
        "ridge",
        "random_forest",
        "hist_gradient_boosting",
        "tabpfn_v2",
        "grud_regression",
    ] + list(VARIANTS.keys())[:-1]
    names = list(dict.fromkeys(names))
    for name in names:
        if name != "persistence" and name not in SELECTED:
            continue
        started = time.perf_counter()
        try:
            if name == "persistence":
                model = PersistenceDynamics()
                parameters = 0
            elif name in VARIANTS:
                choice = SELECTED[name]
                model, ep, _, hist = fit_neural(
                    name,
                    choice["config"],
                    seed,
                    FINAL_WINDOWS,
                    FINAL_TRANSFORM,
                    validation=None,
                    epochs=choice["epochs"],
                    stage="final",
                )
                FINAL_TRAIN_LOG.append(hist)
                parameters = parameter_count(model)
                torch.save(
                    dict(
                        state_dict={
                            k: v.detach().cpu() for k, v in model.state_dict().items()
                        },
                        model=name,
                        config=choice,
                        features=FEATURES,
                        support=model.support.tolist(),
                        seed=seed,
                        training_cutoff=FINAL_TRAIN_CUTOFF,
                    ),
                    OUT / "checkpoints" / f"{name}_seed{seed}.pt",
                )
                if name == "attention_full" and seed == SEEDS[0]:
                    EMBED_MODEL = copy.deepcopy(model).to(DEVICE).eval()
            else:
                model = TabularDynamics(name, SELECTED[name]["config"], seed).fit(
                    FINAL_WINDOWS, FINAL_TRANSFORM
                )
                parameters = np.nan
            fit_seconds = time.perf_counter() - started
            parts = []
            for protocol, windows in protocols.items():
                frame = forecast(model, windows, FINAL_TRANSFORM, protocol, seed, name)
                if protocol == "calorie_one_step_2011":
                    frame = frame.loc[
                        frame.year.eq(2014) & frame.target.eq("food_calories_household")
                    ]
                parts.append(frame)
            result = pd.concat(parts, ignore_index=True)
            pred_path = OUT / "tables" / f"predictions_{name}_seed{seed}.csv.gz"
            write_prediction_csv(result, pred_path)
            PREDICTION_FILES.append(pred_path)
            MODEL_COST.append(
                dict(
                    model=name,
                    seed=seed,
                    parameters=parameters,
                    fit_seconds=fit_seconds,
                    total_seconds=time.perf_counter() - started,
                    training_windows=len(FINAL_WINDOWS),
                )
            )
            log_status(
                "final",
                name,
                "completed",
                f"seed={seed}; scored rows={len(result):,}",
                seed=seed,
            )
            del model, result, parts
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
        except Exception as exc:
            log_status(
                "final", name, "failed", f"{type(exc).__name__}: {exc}", seed=seed
            )
            (OUT / "logs" / f"failure_{name}_{seed}.txt").write_text(
                traceback.format_exc(), encoding="utf-8"
            )
            if name != "tabpfn_v2":
                raise
pd.DataFrame(MODEL_COST).to_csv(OUT / "tables" / "model_compute_cost.csv", index=False)
if FINAL_TRAIN_LOG:
    pd.concat(FINAL_TRAIN_LOG, ignore_index=True).to_csv(
        OUT / "tables" / "training_history_final.csv", index=False
    )
ALL_PRED = pd.concat(
    [
        pd.read_csv(p, dtype={"hhid": str, "origin_group": str})
        for p in PREDICTION_FILES
    ],
    ignore_index=True,
)
print("Final prediction rows:", len(ALL_PRED))
# Run after final fitting has finished. This cell does not retrain models.
import math
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, r2_score
from tqdm.auto import tqdm

KEYS = [
    "protocol",
    "hhid",
    "origin_group",
    "origin",
    "year",
    "horizon",
    "elapsed_years",
    "target",
]
expected = {
    "persistence",
    "ridge",
    "random_forest",
    "hist_gradient_boosting",
    "grud_regression",
    "tabpfn_v2",
    "attention_full",
}
expected_all = expected | set(VARIANTS)
seed_set = {int(seed) for seed in SEEDS}
if len(seed_set) != len(SEEDS):
    raise ValueError("SEEDS must contain distinct values.")
if "ALL_PRED" not in globals() or ALL_PRED.empty:
    raise RuntimeError("Finish the final fitting cell before running this analysis.")

status_frame = pd.DataFrame(STATUS)
if not {"stage", "status", "model", "seed"}.issubset(status_frame.columns):
    raise RuntimeError(
        "Final model/seed status is unavailable. Finish final fitting first."
    )
final_status = status_frame.loc[status_frame.stage.eq("final")].copy()
final_status["seed"] = pd.to_numeric(final_status.seed, errors="raise").astype(int)
final_status = final_status.drop_duplicates(["model", "seed"], keep="last")
completed = {
    name
    for name, group in final_status.groupby("model")
    if set(group.loc[group.status.eq("completed"), "seed"]) == seed_set
}
missing_models = sorted(expected - completed)
unfinished = sorted(expected_all - completed)
if unfinished:
    raise RuntimeError(
        "Final runs are incomplete for: "
        + ", ".join(unfinished)
        + ". Finish or repair final fitting; do not score a partial comparison."
    )
completed = expected_all

print(f"Confirmed: {len(completed)} models; {len(SEEDS)} seeds per model.")
print(
    "Computing metrics and conditional household-group bootstrap; no model retraining."
)

required = KEYS + [
    "model",
    "seed",
    "actual",
    "prediction",
    "persistence",
    "paired",
    "initial_observed_fraction",
    "selection_status",
]
missing_columns = sorted(set(required) - set(ALL_PRED.columns))
if missing_columns:
    raise ValueError(f"Missing prediction columns: {missing_columns}")
pred = ALL_PRED[required].copy()
if pred[KEYS + ["model", "seed"]].isna().any().any():
    raise ValueError("Prediction keys contain missing values.")
for column in ["hhid", "origin_group", "model", "target"]:
    pred[column] = pred[column].astype(str)
pred["seed"] = pd.to_numeric(pred.seed, errors="raise").astype(int)
if set(pred.seed) != seed_set or set(pred.model) != completed:
    raise ValueError(
        "Prediction models/seeds do not match the configured completed runs."
    )
if pred.duplicated(KEYS + ["model", "seed"]).any():
    raise ValueError(
        "Duplicate model/seed forecast rows found. Do not average duplicate runs."
    )
for column in [
    "actual",
    "prediction",
    "persistence",
    "initial_observed_fraction",
    "selection_status",
]:
    pred[column] = pd.to_numeric(pred[column], errors="raise")
    if np.isinf(pred[column].to_numpy(dtype=float)).any():
        raise ValueError(
            f"Infinite values found in {column}. Inspect forecasts before scoring."
        )
if not pred.paired.isin([True, False]).all():
    raise ValueError("paired must contain Boolean values.")
pred["paired"] = pred.paired.astype(bool)
if not np.array_equal(
    pred.paired.to_numpy(), (pred.actual.notna() & pred.persistence.notna()).to_numpy()
):
    raise ValueError(
        "paired flags disagree with observed outcome/persistence availability."
    )
consistency = pred.groupby(KEYS, dropna=False)[
    ["actual", "persistence", "paired"]
].nunique(dropna=False)
if consistency.gt(1).any().any():
    raise ValueError(
        "Models/seeds disagree on actual values, persistence values, or paired support."
    )
del consistency
scale_map = dict(zip(FEATURES, FINAL_TRANSFORM.metric_scale))
if not set(pred.target).issubset(scale_map):
    raise ValueError("An outcome has no training-defined metric scale.")
if any(not np.isfinite(scale_map[t]) or scale_map[t] <= 0 for t in set(pred.target)):
    raise ValueError("Metric scales must be finite and strictly positive.")

# Seed ensembles retain only forecasts observed for every configured seed.
ENSEMBLE = pred.groupby(KEYS + ["model"], dropna=False, as_index=False).agg(
    actual=("actual", "first"),
    prediction=("prediction", "mean"),
    persistence=("persistence", "first"),
    paired=("paired", "first"),
    seeds_recorded=("seed", "nunique"),
    seeds_present=("prediction", "count"),
    initial_observed_fraction=("initial_observed_fraction", "first"),
    selection_status=("selection_status", "first"),
)
ENSEMBLE["complete_seeds"] = ENSEMBLE.seeds_recorded.eq(
    len(SEEDS)
) & ENSEMBLE.seeds_present.eq(len(SEEDS))
wide = ENSEMBLE.loc[ENSEMBLE.complete_seeds].pivot(
    index=KEYS, columns="model", values="prediction"
)
wide = wide.reindex(columns=sorted(completed))
common = wide.dropna(subset=sorted(completed)).reset_index()[KEYS]
if common.empty:
    raise RuntimeError("No common prediction support across all models and seeds.")
ENSEMBLE = ENSEMBLE.merge(
    common.assign(common_support=True), on=KEYS, how="left", validate="many_to_one"
)
ENSEMBLE["common_support"] = ENSEMBLE.common_support.eq(True)
EVAL = ENSEMBLE.loc[
    ENSEMBLE.common_support & ENSEMBLE.paired & ENSEMBLE.actual.notna()
].copy()
if EVAL.empty:
    raise RuntimeError("No observed paired outcomes on common prediction support.")
EVAL["abs_error"] = (EVAL.actual - EVAL.prediction).abs()
EVAL["squared_error"] = (EVAL.actual - EVAL.prediction) ** 2
EVAL["scale"] = EVAL.target.map(scale_map)
EVAL["scaled_abs_error"] = EVAL.abs_error / EVAL.scale
write_prediction_csv(ENSEMBLE, OUT / "tables" / "seed_ensemble_predictions.csv.gz")


def metric_rows(frame, groupcols):
    columns = groupcols + [
        "households",
        "origin_groups",
        "rows",
        "MAE",
        "RMSE",
        "R2",
        "scaled_MAE",
        "spearman",
    ]
    rows = []
    grouped = frame.groupby(groupcols, dropna=False)
    for keys, group in tqdm(
        grouped, total=grouped.ngroups, desc="Metric groups", leave=False
    ):
        if not isinstance(keys, tuple):
            keys = (keys,)
        group = group.loc[np.isfinite(group.actual) & np.isfinite(group.prediction)]
        if group.empty:
            continue
        if group.target.nunique() != 1:
            raise ValueError("Compute outcome-specific metrics before macro averaging.")
        actual = group.actual.to_numpy(dtype=float)
        prediction = group.prediction.to_numpy(dtype=float)
        mae = float(np.mean(np.abs(actual - prediction)))
        row = dict(zip(groupcols, keys))
        row.update(
            households=group.hhid.nunique(),
            origin_groups=group.origin_group.nunique(),
            rows=len(group),
            MAE=mae,
            RMSE=float(np.sqrt(np.mean((actual - prediction) ** 2))),
            R2=(
                float(r2_score(actual, prediction))
                if len(actual) > 1 and np.std(actual) > 0
                else np.nan
            ),
            scaled_MAE=mae / scale_map[group.target.iloc[0]],
            spearman=(
                float(spearmanr(actual, prediction).statistic)
                if len(actual) > 1 and np.std(actual) > 0 and np.std(prediction) > 0
                else np.nan
            ),
        )
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


all_observed = ENSEMBLE.loc[
    ENSEMBLE.complete_seeds & ENSEMBLE.actual.notna() & ENSEMBLE.prediction.notna()
]
metric_rows(all_observed, ["protocol", "year", "horizon", "target", "model"]).to_csv(
    OUT / "tables" / "secondary_all_observed_metrics.csv", index=False
)
coverage_rows = []
coverage_groups = ENSEMBLE.groupby(["protocol", "year", "target", "model"])
for keys, group in tqdm(
    coverage_groups, total=coverage_groups.ngroups, desc="Coverage audit", leave=False
):
    observed = group.actual.dropna()
    predicted = group.prediction.dropna()
    coverage_rows.append(
        dict(
            zip(["protocol", "year", "target", "model"], keys),
            households=group.hhid.nunique(),
            observed_endpoints=int(group.actual.notna().sum()),
            paired_endpoints=int(group.paired.sum()),
            common_support=int((group.common_support & group.paired).sum()),
            complete_seed_predictions=int(group.complete_seeds.sum()),
            observed_zero_fraction=(
                float(observed.eq(0).mean()) if len(observed) else np.nan
            ),
            negative_prediction_fraction=(
                float(predicted.lt(0).mean()) if len(predicted) else np.nan
            ),
        )
    )
pd.DataFrame(coverage_rows).to_csv(
    OUT / "tables" / "prediction_support_audit.csv", index=False
)
METRICS = metric_rows(EVAL, ["protocol", "year", "horizon", "target", "model"])
METRICS.to_csv(OUT / "tables" / "forecast_metrics_common_support.csv", index=False)
PRIMARY = METRICS.loc[
    METRICS.protocol.eq("retrospective_rollout_2007")
    & METRICS.year.eq(2018)
    & METRICS.target.isin(PRIMARY_TARGETS)
]
PRIMARY_MACRO = PRIMARY.groupby("model", as_index=False).agg(
    macro_scaled_MAE=("scaled_MAE", "mean"),
    outcomes=("target", "nunique"),
    minimum_households=("households", "min"),
)
if (
    set(PRIMARY_MACRO.model) != completed
    or not PRIMARY_MACRO.outcomes.eq(len(PRIMARY_TARGETS)).all()
):
    raise RuntimeError(
        "At least one model lacks a prespecified primary outcome. Inspect coverage."
    )
PRIMARY_MACRO.to_csv(
    OUT / "tables" / "primary_final_horizon_comparison.csv", index=False
)

seed_eval = pred.merge(common, on=KEYS, how="inner", validate="many_to_one")
seed_eval = seed_eval.loc[seed_eval.paired & seed_eval.actual.notna()]
SEED_METRICS = metric_rows(
    seed_eval, ["protocol", "year", "horizon", "target", "model", "seed"]
)
SEED_METRICS.to_csv(OUT / "tables" / "forecast_metrics_by_seed.csv", index=False)
seed_primary = SEED_METRICS.loc[
    SEED_METRICS.protocol.eq("retrospective_rollout_2007")
    & SEED_METRICS.year.eq(2018)
    & SEED_METRICS.target.isin(PRIMARY_TARGETS)
]
seed_macro = seed_primary.groupby(["model", "seed"], as_index=False).agg(
    macro_scaled_MAE=("scaled_MAE", "mean"), outcomes=("target", "nunique")
)
seed_macro.loc[seed_macro.outcomes.eq(len(PRIMARY_TARGETS))].to_csv(
    OUT / "tables" / "primary_scores_by_seed.csv", index=False
)


# Joint original-household-group resampling preserves outcome dependence.
# These intervals condition on fitted seed ensembles; they do not refit models.
def paired_bootstrap(left, right, targets):
    merged = left.merge(
        right[KEYS + ["prediction"]],
        on=KEYS,
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )
    merged = merged.loc[merged.target.isin(targets)].dropna(
        subset=["actual", "prediction_a", "prediction_b"]
    )
    if set(merged.target) != set(targets) or merged.origin_group.nunique() < 2:
        return None
    groups = sorted(merged.origin_group.unique())
    group_index = {group: i for i, group in enumerate(groups)}
    sums = np.zeros((len(groups), len(targets)))
    counts = np.zeros_like(sums)
    for j, target in enumerate(targets):
        part = merged.loc[merged.target.eq(target)].copy()
        part["diff"] = (part.actual - part.prediction_a).abs() - (
            part.actual - part.prediction_b
        ).abs()
        aggregate = part.groupby("origin_group").agg(
            total=("diff", "sum"), n=("diff", "size")
        )
        indices = [group_index[group] for group in aggregate.index]
        sums[indices, j] = aggregate.total.to_numpy()
        counts[indices, j] = aggregate.n.to_numpy()
    scales = np.array([scale_map[target] for target in targets])
    point = sums.sum(0) / counts.sum(0)
    draws = []
    rng = np.random.default_rng(20261016)
    for start in tqdm(range(0, N_BOOTSTRAP, 100), desc="Bootstrap draws", leave=False):
        size = min(100, N_BOOTSTRAP - start)
        weights = rng.multinomial(
            len(groups), np.full(len(groups), 1 / len(groups)), size=size
        )
        denominators = weights @ counts
        numerators = weights @ sums
        valid = (denominators > 0).all(axis=1)
        draws.extend(
            np.mean((numerators[valid] / denominators[valid]) / scales, axis=1)
        )
    if not draws:
        return None
    return dict(
        households=merged.hhid.nunique(),
        origin_groups=len(groups),
        paired_rows=len(merged),
        outcomes=len(targets),
        macro_scaled_MAE_difference=float(np.mean(point / scales)),
        CI95_lower=float(np.quantile(draws, 0.025)),
        CI95_upper=float(np.quantile(draws, 0.975)),
        bootstrap_draws=len(draws),
        requested_bootstrap_draws=N_BOOTSTRAP,
    )


final_eval = EVAL.loc[
    EVAL.protocol.eq("retrospective_rollout_2007") & EVAL.year.eq(2018)
].copy()
reference = final_eval.loc[final_eval.model.eq("attention_full")]
bootstrap_rows = []
for comparator in tqdm(
    sorted(completed - {"attention_full"}), desc="Paired model comparisons"
):
    other = final_eval.loc[final_eval.model.eq(comparator)]
    result = paired_bootstrap(reference, other, list(PRIMARY_TARGETS))
    if result is None:
        raise RuntimeError(
            f"Insufficient support for bootstrap comparison: {comparator}"
        )
    bootstrap_rows.append(dict(model="attention_full", comparator=comparator, **result))
BOOTSTRAP = pd.DataFrame(bootstrap_rows)
BOOTSTRAP.to_csv(OUT / "tables" / "primary_paired_household_bootstrap.csv", index=False)

# Training-defined income strata; descriptive audits, not treatment groups.
bj = FEATURES.index("business_income_real2018")
baseline_train = VALUES[FINAL_IDS, 0, bj]
baseline_train = baseline_train[np.isfinite(baseline_train)]
cuts = (
    np.unique(np.quantile(baseline_train, [1 / 3, 2 / 3]))
    if len(baseline_train)
    else np.array([])
)
strata = {
    str(HHIDS[i]): (
        "missing"
        if not np.isfinite(VALUES[i, 0, bj])
        else f'baseline_income_bin_{np.searchsorted(cuts, VALUES[i, 0, bj], side="right") + 1}'
    )
    for i in TEST_IDS
}
EVAL["income_stratum"] = EVAL.hhid.map(strata)
EVAL["history_coverage_group"] = np.where(
    EVAL.initial_observed_fraction < 0.5,
    "less_than_half_observed",
    "at_least_half_observed",
)
subgroups = []
for groupcol in ["income_stratum", "history_coverage_group"]:
    temp = metric_rows(EVAL, ["protocol", "year", "target", "model", groupcol])
    temp["stratifier"] = groupcol
    subgroups.append(temp.rename(columns={groupcol: "group"}))
SUBGROUPS = pd.concat(subgroups, ignore_index=True)
SUBGROUPS.to_csv(OUT / "tables" / "subgroup_error_audit.csv", index=False)

# Outcome-conditioned error audit; this does not rebalance training data.
value_audit = EVAL.assign(
    outcome_value_group=np.select(
        [EVAL.actual.eq(0), EVAL.actual.gt(0)], ["zero", "positive"], default="negative"
    )
)
metric_rows(
    value_audit, ["protocol", "year", "target", "model", "outcome_value_group"]
).to_csv(OUT / "tables" / "zero_positive_error_audit.csv", index=False)

# A training q20 threshold can include far more than 20% when values are tied.
# Low debt or land value is not automatically a poverty event.
tail_rows = []
for (target, name), part in tqdm(
    list(final_eval.groupby(["target", "model"])), desc="Lower-tail ranking"
):
    j = FEATURES.index(target)
    train_values = VALUES[FINAL_IDS][:, YEARS <= FINAL_TRAIN_CUTOFF, j]
    train_values = train_values[np.isfinite(train_values)]
    if not len(train_values):
        continue
    part = part.sort_values("hhid")
    threshold = float(np.quantile(train_values, 0.2))
    event = part.actual.to_numpy() <= threshold
    prevalence = float(event.mean())
    scores = part.prediction.to_numpy()
    k = max(1, int(math.ceil(0.2 * len(part))))
    ranks = np.lexsort((np.random.default_rng(42).random(len(scores)), scores))[:k]
    defined = bool(event.any() and (~event).any())
    precision = float(event[ranks].mean()) if defined else np.nan
    tail_rows.append(
        dict(
            model=name,
            target=target,
            households=part.hhid.nunique(),
            training_q20=threshold,
            test_event_prevalence=prevalence,
            precision_at_20pct=precision,
            recall_at_20pct=(
                float(event[ranks].sum() / event.sum()) if defined else np.nan
            ),
            average_precision=(
                float(average_precision_score(event, -scores)) if defined else np.nan
            ),
            precision_lift_over_prevalence=(
                precision / prevalence if defined else np.nan
            ),
            predicted_tie_fraction=1 - len(np.unique(scores)) / len(scores),
            ranking_defined=defined,
        )
    )
TAIL = pd.DataFrame(tail_rows)
TAIL.to_csv(OUT / "tables" / "relative_lower_tail_ranking.csv", index=False)

print("\nPrimary final-horizon results (lower is better):")
print(PRIMARY_MACRO.sort_values("macro_scaled_MAE").round(5).to_string(index=False))
print("\nPaired differences: attention minus comparator; negative favors attention.")
print(BOOTSTRAP.round(5).to_string(index=False))
print(
    "\nIntervals are descriptive, unadjusted 95% intervals conditional on fitted models."
)
print("Completed analysis. Outputs:", OUT)
