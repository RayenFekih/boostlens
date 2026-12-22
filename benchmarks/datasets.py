"""Public datasets to try `diagnose()` on. Run: `uv run python benchmarks/datasets.py ai4i`.

Source: UCI Machine Learning Repository, licensed CC BY 4.0. Each dataset's page (see `IDS`) names
its authors and the paper to cite. Files are downloaded once into `data/`, which git ignores.

Each case fits a plain XGBoost model on all rows, as a user would, then diagnoses it. The `-clean`
cases drop the columns that give the target away, to see what the checks say about an honest model.
"""

import sys
import urllib.request
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

from boostlens import BoostLens, Context

DATA = Path(__file__).resolve().parent.parent / "data"
UCI = "https://archive.ics.uci.edu"
# id on https://archive.ics.uci.edu/dataset/<id>
IDS = {"ai4i": 601, "diabetes": 296, "bike": 275}

AI4I_FLAGS = ["TWF", "HDF", "PWF", "OSF", "RNF"]  # which way the machine failed
BIKE_LEAKS = ["casual", "registered", "instant"]  # casual + registered = the target; instant = time


def fetch(name: str) -> pd.DataFrame:
    path = DATA / f"uci_{IDS[name]}.csv"
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        urllib.request.urlretrieve(f"{UCI}/static/public/{IDS[name]}/data.csv", path)
    return pd.read_csv(path, encoding="utf-8-sig", na_values="?", low_memory=False)


def ai4i(leaks: bool):
    """Predict machine failure from sensor readings. 3.4% of rows fail."""
    df = fetch("ai4i").assign(Type=lambda d: d["Type"].astype("category"))
    sensors = ["Type", *df.columns[3:8]]
    features = [*sensors, *AI4I_FLAGS] if leaks else sensors
    context = Context(description="Predict machine failure from sensor readings", priority="recall")
    model = XGBClassifier(n_estimators=200, max_depth=4, enable_categorical=True)
    return model, df, df["Machine failure"], features, "average_precision", context


def diabetes(group: bool = True):
    """Predict readmission within 30 days. The same patient has several rows."""
    df = fetch("diabetes").drop(columns=["encounter_id", "diag_1", "diag_2", "diag_3"])
    y = (df.pop("readmitted") == "<30").astype(int)
    features = [c for c in df.columns if c != "patient_nbr"]
    for column in df.select_dtypes(exclude="number"):
        df[column] = df[column].astype("category")
    context = Context(
        description="Predict hospital readmission within 30 days",
        group_column="patient_nbr" if group else None,
    )
    model = XGBClassifier(n_estimators=200, max_depth=4, enable_categorical=True)
    return model, df, y, features, "average_precision", context


def bike(leaks: bool):
    """Predict hourly bike rentals. Rows are hours, in order."""
    df = fetch("bike")
    df["timestamp"] = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
    y = df["cnt"]
    drop = ["dteday", "cnt", "timestamp"] + ([] if leaks else BIKE_LEAKS)
    features = [c for c in df.columns if c not in drop]
    context = Context(description="Predict hourly bike rentals", time_column="timestamp")
    model = XGBRegressor(n_estimators=200, max_depth=4)
    return model, df, y, features, "neg_root_mean_squared_error", context


CASES = {
    "ai4i": lambda: ai4i(leaks=True),
    "ai4i-clean": lambda: ai4i(leaks=False),
    "diabetes": lambda: diabetes(group=True),
    "diabetes-nogroup": lambda: diabetes(group=False),
    "bike": lambda: bike(leaks=True),
    "bike-clean": lambda: bike(leaks=False),
}


def lens(case: str) -> BoostLens:
    model, df, y, features, metric, context = CASES[case]()
    model.fit(df[features], y)
    return BoostLens(model, df, y, metric, context=context)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in CASES:
        sys.exit(f"Usage: python benchmarks/datasets.py <{'|'.join(CASES)}>")
    print(lens(sys.argv[1]).diagnose())
