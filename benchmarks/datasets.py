"""Public datasets to try boostlens on. Run: `uv run python benchmarks/datasets.py ai4i`.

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

# Column meanings and units, as a user would describe them, from each dataset's UCI page. Not the
# rules the synthetic AI4I failures were generated from: those would give the answer away.
AI4I_COLUMNS = {
    "Type": "product quality variant: L (low), M (medium) or H (high)",
    "Air temperature": "air temperature around the machine, in kelvin",
    "Process temperature": "temperature of the machining process, in kelvin",
    "Rotational speed": "rotational speed of the tool, in revolutions per minute",
    "Torque": "torque on the tool, in newton metres",
    "Tool wear": "minutes the current tool has been in use",
    "TWF": "tool wear failure flag",
    "HDF": "heat dissipation failure flag",
    "PWF": "power failure flag",
    "OSF": "overstrain failure flag",
    "RNF": "random failure flag",
}
DIABETES_COLUMNS = {
    "time_in_hospital": "days between admission and discharge",
    "num_lab_procedures": "number of lab tests performed during the encounter",
    "num_medications": "number of medications during the encounter",
    "number_outpatient": "outpatient visits in the year before the hospitalization",
    "number_emergency": "emergency visits in the year before the hospitalization",
    "number_inpatient": "inpatient visits in the year before the hospitalization",
    "admission_type_id": "admission type, e.g. emergency, urgent, elective, newborn",
    "discharge_disposition_id": "where the patient went, e.g. home, expired",
    "admission_source_id": "where the patient came from, e.g. physician referral, emergency room",
}
BIKE_COLUMNS = {
    "instant": "record index",
    "season": "1 winter, 2 spring, 3 summer, 4 fall",
    "yr": "year: 0 for 2011, 1 for 2012",
    "mnth": "month, 1 to 12",
    "hr": "hour, 0 to 23",
    "holiday": "1 if the day is a holiday",
    "weekday": "day of the week",
    "workingday": "1 if the day is neither weekend nor holiday",
    "weathersit": "1 clear, 2 mist or cloudy, 3 light snow or rain, 4 heavy rain, snow or fog",
    "temp": "temperature in Celsius, scaled as (t + 8) / 47",
    "atemp": "feeling temperature in Celsius, scaled as (t + 16) / 66",
    "hum": "relative humidity divided by 100",
    "windspeed": "wind speed divided by 67 (its maximum)",
    "casual": "rentals by casual users in the hour",
    "registered": "rentals by registered users in the hour",
}


# From the dataset's own description (scikit-learn, from StatLib, 1990 U.S. census).
CALIFORNIA_COLUMNS = {
    "MedInc": "median income in the block group",
    "HouseAge": "median house age in the block group",
    "AveRooms": "average number of rooms per household",
    "AveBedrms": "average number of bedrooms per household",
    "Population": "block group population",
    "AveOccup": "average number of household members",
    "Latitude": "block group latitude",
    "Longitude": "block group longitude",
}


def described(descriptions: dict, df: pd.DataFrame, features: list[str]) -> dict:
    """Descriptions of the features used. A name that is not a column is an error, not a skip."""
    if unknown := [name for name in descriptions if name not in df.columns]:
        raise KeyError(f"described columns not in the data: {unknown}")
    return {name: text for name, text in descriptions.items() if name in features}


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
    context = Context(
        description="Predict machine failure from sensor readings",
        target="1 if the machine failed during this process, for any of five failure modes",
        feature_descriptions=described(AI4I_COLUMNS, df, features),
        priority="recall",
    )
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
        target="1 if the patient was readmitted within 30 days of discharge",
        feature_descriptions=described(DIABETES_COLUMNS, df, features),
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
    context = Context(
        description="Predict hourly bike rentals",
        target="number of bikes rented in the hour, by casual and registered users together",
        feature_descriptions=described(BIKE_COLUMNS, df, features),
        time_column="timestamp",
    )
    model = XGBRegressor(n_estimators=200, max_depth=4)
    return model, df, y, features, "neg_root_mean_squared_error", context


def california():
    """Predict the median house value of a census block group. One row per block group."""
    from sklearn.datasets import fetch_california_housing

    data = fetch_california_housing(data_home=DATA, as_frame=True)
    df, y = data.frame, data.frame.pop("MedHouseVal")
    features = list(df.columns)
    context = Context(
        description="Predict house values of California districts from 1990 census data",
        target="median house value of the block group, in hundreds of thousands of dollars",
        feature_descriptions=described(CALIFORNIA_COLUMNS, df, features),
    )
    model = XGBRegressor(n_estimators=200, max_depth=4)
    return model, df, y, features, "neg_root_mean_squared_error", context


CASES = {
    "ai4i": lambda: ai4i(leaks=True),
    "ai4i-clean": lambda: ai4i(leaks=False),
    "diabetes": lambda: diabetes(group=True),
    "diabetes-nogroup": lambda: diabetes(group=False),
    "bike": lambda: bike(leaks=True),
    "bike-clean": lambda: bike(leaks=False),
    "california": california,
}


def lens(case: str) -> BoostLens:
    model, df, y, features, metric, context = CASES[case]()
    model.fit(df[features], y)
    return BoostLens(model, df, y, metric, context=context)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in CASES:
        sys.exit(f"Usage: python benchmarks/datasets.py <{'|'.join(CASES)}>")
    print(lens(sys.argv[1]).diagnose())
